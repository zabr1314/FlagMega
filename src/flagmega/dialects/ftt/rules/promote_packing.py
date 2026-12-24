# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoPacking candidate generation and selected-layout application."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from math import prod

from flagmega.ir import (
    Candidate,
    DType,
    IRModule,
    Node,
    NoneType,
    SelectionPoint,
    TensorType,
    TupleType,
    VectorType,
    get_definition,
    logical_type,
    tensor_type,
    try_div_exactly,
)
from flagmega.ir.ops.tensors.k_major import k_major_layout_name
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.tir.pipeline.transfer_pipeline_validation import transfer_dtype_mismatch
from flagmega.passes.functions import (
    absorb_bank_parameter_transforms,
    lift_parameter_constant_transforms,
)
from flagmega.passes.functions.lift_constant_expressions import _constant_values
from flagmega.rules import DataflowRewriter, RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import make_node


def _matmul_leading_rows(node: Node, module: IRModule) -> int | None:
    """Product of the matmul LHS non-reduction extents (the GEMM M), or None."""

    lhs = module.node_map[node.inputs[0]].type
    shape = getattr(getattr(lhs, "tensor", lhs), "shape", None)
    if not shape or any(not dimension.is_fixed for dimension in shape[:-1]):
        return None
    return prod(dimension.fixed_value for dimension in shape[:-1])


class FttPackingPolicy:
    op_names = frozenset({
        "math.block_scaled_matmul",
        "math.matmul",
        "math.vectorized_matmul",
        "nn.dense_matmul_glu",
        "nn.matmul_glu",
        "nn.qkv_parallel_linear",
    })

    def __init__(
        self,
        *,
        vector_bytes: int,
        k_pack: int,
    ) -> None:
        if any(value <= 0 for value in (vector_bytes, k_pack)):
            raise ValueError("FTT packing geometry must contain positive integers.")
        self.vector_bytes = vector_bytes
        self.k_pack = k_pack

    @property
    def identity(self) -> str:
        """Readable PyFTT rule registration, with no machine identity."""

        return ("pyftt-auto-packing/v2("
                f"vector_bytes={self.vector_bytes},"
                f"k_pack={self.k_pack})")

    def propose(self, module: IRModule, target) -> IRModule:
        capability = getattr(target, "capability", None)
        prefer_logical_matmul = (
            capability is not None
            and (capability.supports(("wmma",)) or capability.supports(("gcu_gemm",)))
        )
        points = self.candidate_points(module, prefer_logical_matmul=prefer_logical_matmul, target=target)
        return target.add_default_selections(
            module,
            points,
            "Select a byte-preserving physical layout from semantic shape and dtype facts.",
            policy_version=self.identity,
        )

    def candidate_points(
        self,
        module: IRModule,
        *,
        prefer_logical_matmul: bool = False,
        target=None,
    ) -> tuple[SelectionPoint, ...]:
        """Enumerate only the candidates registered by portable PyFTT rules."""

        constant_values = cache(lambda: _constant_values(module))
        users: dict[str, list[Node]] = {}
        for consumer in module.nodes:
            for input_id in consumer.inputs:
                users.setdefault(input_id, []).append(consumer)

        feeds_norm = _norm_consumer_predicate(users)

        matmul_default = _packed_matmul_default_selector(module, prefer_logical_matmul, feeds_norm)

        existing = {point.id for point in module.selection_points}
        points: list[SelectionPoint] = []
        for node in module.nodes:
            root_id = (str(node.metadata.get("vectorization_root")) if node.op == "math.vectorized_matmul"
                       and node.metadata.get("vectorization_root") is not None else node.id)
            point_id = f"packing.{root_id}"
            if point_id in existing:
                continue
            if (node.op == "math.vectorized_matmul" and self._can_pack_vectorized_matmul(node, module)):
                parameters = self._vectorized_k_major_parameters(node, module)
                assert parameters is not None
                layout = str(parameters["layout"])
                if not _supports_packed_projection(node, module, target, layout, constant_values):
                    continue
                points.append(
                    SelectionPoint(
                        id=point_id,
                        kind="packing",
                        candidates=(
                            Candidate(
                                "packing.logical",
                                {"layout": "logical"},
                                {"requires_offline_pack": False},
                            ),
                            Candidate(
                                f"packing.{layout}",
                                parameters,
                                {
                                    "requires_offline_pack":
                                    True,
                                    "byte_count_preserving":
                                    True,
                                    "constant_recipe": (("unpack", "pack", "pack", "pack",
                                                         "permute") if bool(node.attrs.get("transpose_b", False)) else
                                                        ("unpack", "permute", "pack", "pack", "pack", "permute")),
                                    "vector_type":
                                    True,
                                    "preserves_vectorized_result":
                                    True,
                                },
                            ),
                        ),
                        default_candidate=matmul_default(node, f"packing.{layout}"),
                        owner=node.id,
                    ))
                continue
            if node.op == "nn.qkv_parallel_linear":
                # The fused RHS materializes an owner-local weight per block.
                # Keep the independent projections for buckets sharing one byte layout.
                if module.metadata.get("pinned_readonly"):
                    continue
                parameters = self._qkv_k_major_parameters(node, module)
                if (
                    parameters is None
                    or not self._can_pack_qkv(node, module, parameters, constant_values)
                    or not _supports_packed_projection(node, module, target, parameters["layout"], constant_values)
                ):
                    continue
                layout = str(parameters["layout"])
                points.append(
                    SelectionPoint(
                        id=point_id,
                        kind="packing",
                        candidates=(
                            Candidate(
                                "packing.logical",
                                {"layout": "logical"},
                                {"requires_offline_pack": False},
                            ),
                            Candidate(
                                f"packing.{layout}",
                                parameters,
                                {
                                    "requires_offline_pack": True,
                                    "byte_count_preserving": True,
                                    "constant_recipe": ("permute", "pack", "pack", "pack", "permute"),
                                    "vector_type": True,
                                    "three_independent_weights": True,
                                },
                            ),
                        ),
                        default_candidate=f"packing.{layout}",
                        owner=node.id,
                    ))
                continue
            if ((node.op == "math.matmul" and self._can_pack_dense_matmul(node, module))
                    or (node.op == "nn.dense_matmul_glu" and self._can_pack_dense_glu(node, module))):
                dense = self._dense_k_major_parameters(module.node_map[node.inputs[1]].type.dtype)
                assert dense is not None
                candidates = (Candidate("packing.logical", {"layout": "logical"}, {"requires_offline_pack": False}),)
                default = "packing.logical"
                if (node.metadata.get("kernel_program_kind") != "ordinary"
                        and _supports_packed_projection(node, module, target, dense["layout"], constant_values)):
                    packed = f"packing.{dense['layout']}"
                    candidates += (Candidate(
                        packed, dense, {"requires_offline_pack": True, "byte_count_preserving": True,
                                        "constant_recipe": ("reshape", "permute", "reshape")},
                    ),)
                    default = matmul_default(node, packed)
                points.append(SelectionPoint(
                    id=point_id, kind="packing", candidates=candidates, default_candidate=default, owner=node.id,
                ))
                continue
            if node.op not in {"math.block_scaled_matmul", "nn.matmul_glu"} or not self._can_pack(node, module):
                continue
            points.append(
                SelectionPoint(
                    id=point_id,
                    kind="packing",
                    candidates=(
                        Candidate("packing.logical", {"layout": "logical"}, {"requires_offline_pack": False}),
                        Candidate(
                            "packing.n_major_k_packed",
                            {
                                "layout": "n_major_k_packed",
                                "vector_bytes": self.vector_bytes,
                                "k_pack": self.k_pack,
                            },
                            {"requires_offline_pack": False, "byte_preserving_view": True},
                        ),
                    ),
                    default_candidate="packing.n_major_k_packed",
                    owner=node.id,
                ))
        return tuple(points)

    def apply(self, module: IRModule, target) -> IRModule:
        selected = module.selection_map
        points = {point.id: point for point in module.selection_points}
        points_by_owner = {point.owner: point for point in module.selection_points if point.kind == "packing"}

        def matches(node: Node, _module: IRModule) -> bool:
            point = points_by_owner.get(node.id)
            record = None if point is None else selected.get(point.id)
            if node.op not in self.op_names or record is None:
                return False
            point = points.get(record.point_id)
            if point is None:
                return False
            candidate = next(
                (value for value in point.candidates if value.id == record.candidate_id),
                None,
            )
            return (candidate is not None and candidate.parameters.get("layout", "logical") != "logical")

        def rewrite(node: Node, current: IRModule) -> RewriteResult:
            point = points_by_owner[node.id]
            candidate = next(value for value in point.candidates if value.id == selected[point.id].candidate_id)
            if node.op == "math.vectorized_matmul":
                return self._pack_vectorized_matmul(node, current, candidate)
            if node.op == "nn.qkv_parallel_linear":
                return self._pack_qkv_parallel_linear(node, current, candidate)
            if node.op == "nn.dense_matmul_glu":
                return self._pack_dense_glu(node, current, candidate)
            if node.op == "math.matmul":
                return self._pack_dense_matmul(node, current, candidate)
            k_pack = int(candidate.parameters["k_pack"])
            weight_ids = ((node.inputs[1], ) if node.op == "math.block_scaled_matmul" else
                          (node.inputs[1], node.inputs[2]))
            helpers: list[Node] = []
            replacements: dict[str, str] = {}
            k_vector = 0
            for input_id in weight_ids:
                weight = current.node_map[input_id]
                assert isinstance(weight.type, TensorType) and isinstance(weight.type.dtype, DType)
                k_vector = int(candidate.parameters["vector_bytes"]) // weight.type.dtype.itemsize
                lanes = (k_pack, k_vector)
                packed_k = try_div_exactly(weight.type.shape[1], _product(lanes))
                assert packed_k is not None
                packed_type = tensor_type(
                    VectorType(weight.type.dtype, lanes),
                    (weight.type.shape[0], packed_k),
                    layout=weight.type.layout,
                )
                packed_id = f"{input_id}.packed_for.{node.id}"
                helpers.append(
                    Node(
                        id=packed_id,
                        op="tensors.pack",
                        inputs=(input_id, ),
                        type=packed_type,
                        attrs={"lanes": lanes, "axes": (1, 1)},
                        metadata={
                            "packed_from": input_id,
                            "packed_for": node.id,
                            "packed_layout": "n_major_k_packed",
                        },
                    ))
                replacements[input_id] = packed_id
            inputs = tuple(replacements.get(input_id, input_id) for input_id in node.inputs)
            packed_op = ("math.packed_block_scaled_matmul"
                         if node.op == "math.block_scaled_matmul" else "nn.packed_matmul_glu")
            packed_attrs = {
                **dict(node.attrs),
                "k_pack": k_pack,
                "k_vector": k_vector,
                "packed_layout": "n_major_k_packed",
            }
            return RewriteResult(
                replace(
                    node,
                    op=packed_op,
                    inputs=inputs,
                    attrs=packed_attrs,
                    metadata={
                        **dict(node.metadata),
                        "packed_from": node.op,
                        "packing_candidate": candidate.id,
                    },
                ), tuple(helpers))

        packed = DataflowRewriter((
            RewriteRule("ftt-auto-packing", matches, rewrite),
            RewriteRule("DecomposeLogicalQKV", _can_decompose_qkv, _decompose_logical_qkv,
                        root_ops=("nn.qkv_parallel_linear",)),
        )).rewrite(module)
        vector_weights = {}
        for node in packed.nodes:
            if node.op != "math.vectorized_matmul":
                continue
            rhs = packed.node_map[node.inputs[1]]
            if rhs.op != "tensors.pack":
                continue
            source = _parameter_transform_origin(rhs, packed)
            if source.metadata.get("offline_vector_rhs"):
                vector_weights[rhs.id] = replace(
                    rhs,
                    metadata={**dict(rhs.metadata), "packed_from": source.id, "packed_layout": "output_axis"},
                )
        if vector_weights:
            packed = replace(packed, nodes=tuple(vector_weights.get(node.id, node) for node in packed.nodes))
        return absorb_bank_parameter_transforms(lift_parameter_constant_transforms(packed))

    def _pack_vectorized_matmul(
        self,
        node: Node,
        module: IRModule,
        candidate: Candidate,
    ) -> RewriteResult:
        """Apply reference ``PackMatMulRhsKMajor`` without scalarizing the graph."""

        n_vector = int(candidate.parameters["n_vector"])
        k_pack = int(candidate.parameters["k_pack"])
        k_vector = int(candidate.parameters["k_vector"])
        rhs = module.node_map[node.inputs[1]]
        helpers: list[Node] = []

        def append(
            suffix: str,
            op: str,
            inputs: tuple[Node, ...],
            attrs: Mapping[str, object],
            *,
            metadata: Mapping[str, object] | None = None,
        ) -> Node:
            definition = get_definition(op)
            prepared = definition.prepare(inputs, attrs)
            helper = Node(
                id=f"{node.id}.rhs_k_major.{suffix}",
                op=op,
                inputs=tuple(value.id for value in prepared.inputs),
                type=prepared.result_type,
                effect=prepared.effect,
                attrs=prepared.attrs,
                metadata={} if metadata is None else metadata,
            )
            helpers.append(helper)
            return helper

        transpose_b = bool(node.attrs.get("transpose_b", False))
        n_axis = 0 if transpose_b else 1
        scalar_rhs = append("unpack_n", "tensors.unpack", (rhs, ), {"axes": (n_axis, )})
        n_major = scalar_rhs
        if not transpose_b:
            n_major = append("transpose_kn", "tensors.permute", (scalar_rhs, ), {"axes": (1, 0)})
        packed_k_vector = append(
            "k_vector",
            "tensors.pack",
            (n_major, ),
            {"lanes": (k_vector, ), "axes": (1, )},
        )
        packed_k = append(
            "k_pack",
            "tensors.pack",
            (packed_k_vector, ),
            {"lanes": (k_pack, ), "axes": (1, )},
        )
        packed_n = append(
            "n_vector",
            "tensors.pack",
            (packed_k, ),
            {"lanes": (n_vector, ), "axes": (0, )},
        )
        packed_rhs = append(
            "physical",
            "tensors.permute",
            (packed_n, ),
            {"axes": (1, 0)},
            metadata={
                "packed_from": _parameter_transform_source(rhs, module),
                "packed_for": node.id,
                "packed_layout": "k_major",
                "vector_lanes": (n_vector, k_pack, k_vector),
            },
        )
        none_definition = get_definition("builtin.none")
        none_prepared = none_definition.prepare((), {})
        none = Node(
            id=f"{node.id}.packed_none",
            op="builtin.none",
            inputs=(),
            type=none_prepared.result_type,
            effect=none_prepared.effect,
            attrs=none_prepared.attrs,
        )
        helpers.append(none)
        definition = get_definition("ftt.packed_matmul")
        output_type = node.type
        assert isinstance(output_type, TensorType)
        output_dtype = (output_type.dtype.elem_type if isinstance(output_type.dtype, VectorType) else output_type.dtype)
        prepared = definition.prepare(
            (module.node_map[node.inputs[0]], packed_rhs, none, none),
            {
                "fused_reduce": False,
                "output_data_type": output_dtype,
                "rhs_layout": "k_major",
                **({"reduction_order": node.attrs["reduction_order"]} if "reduction_order" in node.attrs else {}),
            },
        )
        if prepared.result_type != node.type:
            raise AssertionError("K-major PackedMatMul must preserve VectorizedMatMul's result type.")
        replacement = replace(
            node,
            op="ftt.packed_matmul",
            inputs=tuple(value.id for value in prepared.inputs),
            type=prepared.result_type,
            effect=prepared.effect,
            attrs=prepared.attrs,
            metadata={
                **dict(node.metadata),
                "packed_from": node.op,
                "packing_candidate": candidate.id,
            },
        )
        return RewriteResult(replacement, tuple(helpers))

    def _pack_qkv_parallel_linear(
        self,
        node: Node,
        module: IRModule,
        candidate: Candidate,
    ) -> RewriteResult:
        n_vector = int(candidate.parameters["n_vector"])
        k_vector = int(candidate.parameters["k_vector"])
        k_pack = int(candidate.parameters["k_pack"])
        helpers: list[Node] = []

        def append(
            node_id: str,
            op: str,
            inputs: tuple[Node, ...],
            attrs: Mapping[str, object],
            *,
            metadata: Mapping[str, object] | None = None,
        ) -> Node:
            definition = get_definition(op)
            prepared = definition.prepare(inputs, attrs)
            helper = Node(
                id=node_id,
                op=op,
                inputs=tuple(value.id for value in prepared.inputs),
                type=prepared.result_type,
                effect=prepared.effect,
                attrs=prepared.attrs,
                metadata={} if metadata is None else metadata,
            )
            helpers.append(helper)
            return helper

        packed_weights: list[Node] = []
        for role, input_id in zip(("q", "k", "v"), node.inputs[1:4], strict=True):
            weight = module.node_map[input_id]
            packed_from = _parameter_transform_source(weight, module)
            prefix = f"{node.id}.{role}_weight_pack"
            transposed = append(
                f"{prefix}.transpose_nk",
                "tensors.permute",
                (weight, ),
                {"axes": (1, 0)},
            )
            packed_k_vector = append(
                f"{prefix}.k_vector",
                "tensors.pack",
                (transposed, ),
                {"lanes": (k_vector, ), "axes": (1, )},
            )
            packed_k = append(
                f"{prefix}.k_pack",
                "tensors.pack",
                (packed_k_vector, ),
                {"lanes": (k_pack, ), "axes": (1, )},
            )
            packed_n = append(
                f"{prefix}.n_vector",
                "tensors.pack",
                (packed_k, ),
                {"lanes": (n_vector, ), "axes": (0, )},
            )
            packed_weights.append(
                append(
                    f"{prefix}.k_major",
                    "tensors.permute",
                    (packed_n, ),
                    {"axes": (1, 0)},
                    metadata={
                        "packed_from": packed_from,
                        "packed_for": node.id,
                        "packed_layout": "k_major",
                        "vector_lanes": (n_vector, k_pack, k_vector),
                    },
                ))

        packed_biases: list[Node] = []
        for role, input_id in zip(("q", "k", "v"), node.inputs[4:7], strict=True):
            bias = module.node_map[input_id]
            if isinstance(bias.type, TensorType):
                bias = append(
                    f"{node.id}.{role}_bias_pack.n_vector",
                    "tensors.pack",
                    (bias, ),
                    {"lanes": (n_vector, ), "axes": (0, )},
                    metadata={
                        "packed_from": bias.id,
                        "packed_for": node.id,
                        "packed_layout": "n_vector",
                    },
                )
            packed_biases.append(bias)

        projection_inputs = (
            module.node_map[node.inputs[0]],
            *packed_weights,
            *packed_biases,
            *(module.node_map[input_id] for input_id in node.inputs[7:13]),
        )
        packed_definition = get_definition("ftt.packed_qkv_parallel_linear")
        packed_prepared = packed_definition.prepare(
            projection_inputs,
            {
                "num_heads": node.attrs["num_heads"],
                "num_kv_heads": node.attrs["num_kv_heads"],
                "output_data_type": node.attrs["output_data_type"],
                "rhs_layout": "k_major",
                "reduction_order": node.attrs.get("reduction_order", "relaxed"),
            },
        )
        packed_projection = Node(
            id=f"{node.id}.packed_projection",
            op="ftt.packed_qkv_parallel_linear",
            inputs=tuple(value.id for value in packed_prepared.inputs),
            type=packed_prepared.result_type,
            effect=packed_prepared.effect,
            attrs=packed_prepared.attrs,
            metadata={
                **dict(node.metadata),
                "packed_from": node.op,
                "packing_candidate": candidate.id,
                # FoldGetItemTuple makes the wrapper tuple dead.  Preserve the
                # editable packing decision by moving its owner to the packed
                # semantic projection that survives DCE.
                "selection_owner_for": node.id,
            },
        )
        helpers.append(packed_projection)

        combine = append(
            f"{node.id}.packed_combine",
            "ftt.packed_qkv_parallel_linear_combine",
            (packed_projection, ),
            {"output_type": packed_projection.type},
            metadata={
                "packed_from": node.op,
                "packing_candidate": candidate.id,
            },
        )

        unpacked: list[Node] = []
        for index, role in enumerate(("q", "k", "v")):
            item = append(
                f"{node.id}.{role}.packed",
                "builtin.get_item",
                (combine, ),
                {"index": index},
            )
            unpacked.append(append(
                f"{node.id}.{role}",
                "tensors.unpack",
                (item, ),
                {"axes": (1, )},
            ))

        tuple_definition = get_definition("builtin.tuple")
        tuple_prepared = tuple_definition.prepare(tuple(unpacked), {})
        replacement = replace(
            node,
            op="builtin.tuple",
            inputs=tuple(value.id for value in tuple_prepared.inputs),
            type=tuple_prepared.result_type,
            effect=tuple_prepared.effect,
            attrs=tuple_prepared.attrs,
            metadata={
                **dict(node.metadata),
                "packed_from": node.op,
                "packing_candidate": candidate.id,
            },
        )
        return RewriteResult(replacement, tuple(helpers))

    def _pack_dense_matmul(
        self,
        node: Node,
        module: IRModule,
        candidate: Candidate,
    ) -> RewriteResult:
        n_lane = int(candidate.parameters["n_lane"])
        k_lane = int(candidate.parameters["k_lane"])
        payload_groups = int(candidate.parameters["payload_groups"])
        payload_width = int(candidate.parameters["payload_width"])
        packed_layout = str(candidate.parameters["layout"])
        weight = module.node_map[node.inputs[1]]
        assert isinstance(weight.type, TensorType)
        n = weight.type.shape[0].fixed_value
        k = weight.type.shape[1].fixed_value
        assert n is not None and k is not None
        helpers: list[Node] = []

        def append(suffix: str, op: str, input_node: Node, attrs, *, metadata=None) -> Node:
            definition = get_definition(op)
            prepared = definition.prepare((input_node, ), attrs)
            helper = Node(
                id=f"{node.id}.{weight.id}_pack.{suffix}",
                op=op,
                inputs=tuple(value.id for value in prepared.inputs),
                type=prepared.result_type,
                effect=prepared.effect,
                attrs=prepared.attrs,
                metadata={} if metadata is None else metadata,
            )
            helpers.append(helper)
            return helper

        split = append(
            "split_lanes",
            "tensors.reshape",
            weight,
            {"shape": (n // n_lane, n_lane, k // k_lane, k_lane)},
        )
        lane_major = append(
            "lane_major",
            "tensors.permute",
            split,
            {"axes": (2, 0, 1, 3)},
        )
        metadata = {
            "packed_from": weight.id,
            "packed_for": node.id,
            "packed_layout": packed_layout,
        }
        if "rdata_group" in weight.metadata:
            metadata["rdata_group"] = weight.metadata["rdata_group"]
        physical = append(
            "physical",
            "tensors.reshape",
            lane_major,
            {"shape": (k // k_lane, n // n_lane, payload_groups, payload_width)},
            metadata=metadata,
        )
        definition = get_definition("math.packed_dense_matmul")
        prepared = definition.prepare(
            (module.node_map[node.inputs[0]], physical),
            {
                "packed_layout": packed_layout, "logical_n": None,
                **({"output_data_type": node.attrs["output_data_type"]} if "output_data_type" in node.attrs else {}),
                **({"reduction_order": node.attrs["reduction_order"]} if "reduction_order" in node.attrs else {})
            },
        )
        replacement = replace(
            node,
            op="math.packed_dense_matmul",
            inputs=tuple(value.id for value in prepared.inputs),
            type=prepared.result_type,
            effect=prepared.effect,
            attrs=prepared.attrs,
            metadata={
                **dict(node.metadata),
                "packed_from": node.op,
                "packing_candidate": candidate.id,
            },
        )
        return RewriteResult(replacement, tuple(helpers))

    def _pack_dense_glu(
        self,
        node: Node,
        module: IRModule,
        candidate: Candidate,
    ) -> RewriteResult:
        n_lane = int(candidate.parameters["n_lane"])
        k_lane = int(candidate.parameters["k_lane"])
        payload_groups = int(candidate.parameters["payload_groups"])
        payload_width = int(candidate.parameters["payload_width"])
        packed_layout = str(candidate.parameters["layout"])
        helpers: list[Node] = []
        packed_weights: list[Node] = []

        def append(
            source_name: str,
            suffix: str,
            op: str,
            inputs: tuple[Node, ...],
            attrs: Mapping[str, object],
            *,
            metadata: Mapping[str, object] | None = None,
        ) -> Node:
            definition = get_definition(op)
            prepared = definition.prepare(inputs, attrs)
            helper = Node(
                id=f"{node.id}.{source_name}_pack.{suffix}",
                op=op,
                inputs=tuple(value.id for value in prepared.inputs),
                type=prepared.result_type,
                effect=prepared.effect,
                attrs=prepared.attrs,
                metadata={} if metadata is None else metadata,
            )
            helpers.append(helper)
            return helper

        for input_id in node.inputs[1:3]:
            weight = module.node_map[input_id]
            assert isinstance(weight.type, TensorType)
            n = weight.type.shape[0].fixed_value
            k = weight.type.shape[1].fixed_value
            assert n is not None and k is not None
            split = append(
                input_id,
                "split_lanes",
                "tensors.reshape",
                (weight, ),
                {"shape": (n // n_lane, n_lane, k // k_lane, k_lane)},
            )
            lane_major = append(
                input_id,
                "lane_major",
                "tensors.permute",
                (split, ),
                {"axes": (2, 0, 1, 3)},
            )
            metadata = {
                "packed_from": input_id,
                "packed_for": node.id,
                "packed_layout": packed_layout,
            }
            if "rdata_group" in weight.metadata:
                metadata["rdata_group"] = weight.metadata["rdata_group"]
            packed_weights.append(
                append(
                    input_id,
                    "physical",
                    "tensors.reshape",
                    (lane_major, ),
                    {"shape": (k // k_lane, n // n_lane, payload_groups, payload_width)},
                    metadata=metadata,
                ))

        inputs = (module.node_map[node.inputs[0]], packed_weights[0], packed_weights[1])
        definition = get_definition("nn.packed_dense_matmul_glu")
        prepared = definition.prepare(
            inputs, {
                "activation": node.attrs["activation"],
                "round_activation": node.attrs.get("round_activation", True),
                "gate_clamp_max": node.attrs.get("gate_clamp_max"),
                "up_clamp": node.attrs.get("up_clamp"),
                "packed_layout": packed_layout,
                "reduction_order": node.attrs.get("reduction_order", "relaxed"),
            })
        replacement = replace(
            node,
            op="nn.packed_dense_matmul_glu",
            inputs=tuple(value.id for value in prepared.inputs),
            type=prepared.result_type,
            effect=prepared.effect,
            attrs=prepared.attrs,
            metadata={
                **dict(node.metadata),
                "packed_from": node.op,
                "packing_candidate": candidate.id,
            },
        )
        return RewriteResult(replacement, tuple(helpers))

    def _can_pack_dense_matmul(self, node: Node, module: IRModule) -> bool:
        if (node.attrs.get("round_product") or bool(node.attrs.get("transpose_a", False))
                or not bool(node.attrs.get("transpose_b", False))):
            return False
        value = module.node_map[node.inputs[1]]
        value_type = value.type
        if not isinstance(value_type, TensorType) or value_type.dtype not in (DType.BFLOAT16, DType.FLOAT16):
            return False
        dense = self._dense_k_major_parameters(value_type.dtype)
        return dense is not None and (value.op in {"builtin.weight", "builtin.var"} and
                                      (value.op == "builtin.weight" or "function_parameter" in value.metadata)
                                      and isinstance(value_type, TensorType) and value_type.rank == 2
                                      and try_div_exactly(value_type.shape[0], int(dense["n_lane"])) is not None
                                      and try_div_exactly(value_type.shape[1], int(dense["k_lane"])) is not None)

    def _vectorized_k_major_parameters(
        self,
        node: Node,
        module: IRModule,
    ) -> dict[str, object] | None:
        lhs = module.node_map[node.inputs[0]].type
        rhs = module.node_map[node.inputs[1]].type
        if (not isinstance(lhs, TensorType) or not isinstance(rhs, TensorType) or isinstance(lhs.dtype, VectorType)
                or not isinstance(rhs.dtype, VectorType) or len(rhs.dtype.lanes) != 1
                or not isinstance(rhs.dtype.elem_type, DType) or rhs.dtype.elem_type == DType.FLOAT8_E4M3FN
                or self.vector_bytes % rhs.dtype.elem_type.itemsize):
            return None
        n_vector = rhs.dtype.lanes[0]
        k_vector = self.vector_bytes // rhs.dtype.elem_type.itemsize
        if n_vector != k_vector:
            return None
        k_axis = 1 if bool(node.attrs.get("transpose_b", False)) else 0
        if try_div_exactly(rhs.shape[k_axis], self.k_pack * k_vector) is None:
            return None
        return {
            "layout": k_major_layout_name(n_vector, self.k_pack * k_vector),
            "vector_bytes": self.vector_bytes,
            "n_vector": n_vector,
            "k_pack": self.k_pack,
            "k_vector": k_vector,
        }

    def _can_pack_vectorized_matmul(self, node: Node, module: IRModule) -> bool:
        if (node.op != "math.vectorized_matmul" or bool(node.attrs.get("transpose_a", False))
                or tuple(node.attrs.get("lhs_axes", ())) or not node.attrs.get("output_axes")
                or any(axis != 1 for axis in node.attrs["output_axes"])):
            return False
        n_axis = 0 if bool(node.attrs.get("transpose_b", False)) else 1
        if tuple(node.attrs.get("rhs_axes", ())) != (n_axis, ):
            return False
        if _parameter_transform_origin(module.node_map[node.inputs[1]], module).metadata.get("offline_vector_rhs"):
            return False
        parameters = self._vectorized_k_major_parameters(node, module)
        return (parameters is not None and _is_offline_parameter_transform(node.inputs[1], module)
                and prod(node.attrs.get("output_lanes", ())) == int(parameters["n_vector"]))

    def _qkv_k_major_parameters(
        self,
        node: Node,
        module: IRModule,
    ) -> dict[str, object] | None:
        if any(node.attrs.get(f"{role}_weight_encoding") is not None for role in ("q", "k", "v")):
            return None
        input_type = module.node_map[node.inputs[0]].type
        if not isinstance(input_type, TensorType) or not isinstance(input_type.dtype, DType):
            return None
        output_dtype = DType(node.attrs["output_data_type"])
        weights = tuple(module.node_map[input_id].type for input_id in node.inputs[1:4])
        if (self.vector_bytes % input_type.dtype.itemsize or self.vector_bytes % output_dtype.itemsize
                or any(not isinstance(weight, TensorType) or not isinstance(weight.dtype, DType) or self.vector_bytes %
                       weight.dtype.itemsize for weight in weights)):
            return None
        weight_dtype = weights[0].dtype
        assert isinstance(weight_dtype, DType)
        if any(weight.dtype != weight_dtype for weight in weights):
            return None
        n_vector = self.vector_bytes // output_dtype.itemsize
        k_vector = self.vector_bytes // weight_dtype.itemsize
        return {
            "layout": k_major_layout_name(n_vector, self.k_pack * k_vector),
            "vector_bytes": self.vector_bytes,
            "n_vector": n_vector,
            "k_pack": self.k_pack,
            "k_vector": k_vector,
        }

    def _can_pack_qkv(self, node: Node, module: IRModule, parameters, constant_values) -> bool:
        n_vector = int(parameters["n_vector"])
        k_width = int(parameters["k_pack"]) * int(parameters["k_vector"])
        for input_id in node.inputs[1:4]:
            weight = module.node_map[input_id]
            origin = _parameter_transform_origin(weight, module)
            # The fused K-major ABI requires compiler-owned weights, including
            # when low-precision runtime weights match the packed kernel dtype.
            if (not isinstance(weight.type, TensorType) or weight.type.rank != 2
                    or try_div_exactly(weight.type.shape[0], k_width) is None
                    or try_div_exactly(weight.type.shape[1], n_vector) is None
                    or (origin.op == "builtin.var" and origin.id not in constant_values())):
                return False
        for input_id in node.inputs[4:7]:
            bias = module.node_map[input_id]
            if isinstance(bias.type, TensorType) and (bias.type.rank != 1
                                                      or try_div_exactly(bias.type.shape[0], n_vector) is None):
                return False
        return True

    def _can_pack_dense_glu(self, node: Node, module: IRModule) -> bool:
        dtype = module.node_map[node.inputs[1]].type.dtype
        if dtype not in (DType.BFLOAT16, DType.FLOAT16):
            return False
        dense = self._dense_k_major_parameters(dtype)
        if dense is None:
            return False
        for input_id in node.inputs[1:3]:
            value = module.node_map[input_id]
            value_type = value.type
            if (value.op not in {"builtin.weight", "builtin.var"}
                    or (value.op == "builtin.var" and "function_parameter" not in value.metadata)
                    or not isinstance(value_type, TensorType) or value_type.rank != 2
                    or value_type.dtype != dtype
                    or try_div_exactly(value_type.shape[0], int(dense["n_lane"])) is None
                    or try_div_exactly(value_type.shape[1], int(dense["k_lane"])) is None):
                return False
        return True

    def _can_pack(self, node: Node, module: IRModule) -> bool:
        # GGUF IQ/Q weights are already physically packed.  Treating their
        # logical FLOAT8 view as an offline FP8 vector layout would invoke
        # tensors.pack/unpack and destroy the byte-preserving representation;
        # native quantized kernels consume the ordinary row-major byte range.
        if node.attrs.get("weight_encoding") is not None or (node.attrs.get("gate_weight_encoding") is not None
                                                             or node.attrs.get("up_weight_encoding") is not None):
            return False
        weight_ids = (node.inputs[1], ) if node.op == "math.block_scaled_matmul" else (node.inputs[1], node.inputs[2])
        for input_id in weight_ids:
            value_type = module.node_map[input_id].type
            if (not isinstance(value_type, TensorType) or value_type.rank != 2
                    or value_type.dtype != DType.FLOAT8_E4M3FN):
                return False
            if self.vector_bytes % value_type.dtype.itemsize:
                return False
            k_vector = self.vector_bytes // value_type.dtype.itemsize
            if try_div_exactly(value_type.shape[1], self.k_pack * k_vector) is None:
                return False
        return True

    def _dense_k_major_parameters(self, dtype: DType):
        if self.vector_bytes % dtype.itemsize:
            return None
        vector_lane = self.vector_bytes // dtype.itemsize
        n_lane = vector_lane
        k_lane = self.k_pack * vector_lane
        return {
            "layout": k_major_layout_name(n_lane, k_lane),
            "n_lane": n_lane,
            "k_lane": k_lane,
            "payload_groups": self.k_pack,
            "payload_width": n_lane * vector_lane,
        }


def _norm_consumer_predicate(users):
    def feeds_norm(node: Node) -> bool:
        # A projection feeding a residual add + RMS-norm epilogue keeps its
        # packed layout: it either fuses into the packed matmul_norm_stats
        # microkernel or stays a packed gemv whose residual add is loop
        # carried to a later norm (that add may be a function output with no
        # in-function consumer, so treat a residual math.add as norm-bound).
        # A logical (tensor-core) layout cannot satisfy that partial. Walk a
        # few hops through boxing/reshard adapters; lm_head feeds a cast (no
        # residual add) and still flips to the WMMA path.
        frontier = [node.id]
        for _ in range(4):
            nxt: list[str] = []
            for value_id in frontier:
                for consumer in users.get(value_id, ()):
                    if ("norm" in consumer.op or consumer.op in {"math.add", "math.vectorized_binary"}):
                        return True
                    nxt.append(consumer.id)
            frontier = nxt
        return False
    return feeds_norm


def _packed_matmul_default_selector(module, prefer_logical_matmul, feeds_norm):
    def matmul_default(node: Node, packed_layout: str) -> str:
        # M==1 is gemv (packed k-major floods CUs via split-K); M>1 is GEMM,
        # where a logical layout exposes a tensor-core tl.dot kernel. Only
        # prefer logical when the target can do WMMA and the matmul does not
        # feed a norm-stats fused epilogue (which needs the packed layout).
        if (
            module.metadata.get("single_gpu_ordinary_decode")
            and node.metadata.get("kernel_program_kind") == "ordinary"
        ):
            return "packing.logical"
        if node.attrs.get("reduction_order", "relaxed") != "relaxed":
            return packed_layout
        if not prefer_logical_matmul:
            return packed_layout
        rows = _matmul_leading_rows(node, module)
        if rows is None or rows <= 1 or (rows < 16 and feeds_norm(node)):
            return packed_layout
        return "packing.logical"
    return matmul_default


def _supports_packed_projection(node, module, target, layout, constant_values):
    if effective_execution_mesh(module, node) == ExecutionMesh.dynamic():
        return False
    catalog = getattr(target, "triton_implementation_model", None)
    if catalog is None:
        return True
    arguments = tuple(module.node_map[value].type for value in node.inputs)
    program_kind = node.metadata.get("kernel_program_kind", module.metadata.get("kernel_program_kind"))
    rows = _matmul_leading_rows(node, module)
    if node.op == "nn.qkv_parallel_linear":
        implementations = catalog.find("qkv_parallel_linear", input_kind="fused_rhs", rhs_layout="k_major")
        weights, outputs = arguments[1:4], logical_type(node.type).fields
        # The canonical dispatch has one homogeneous fused weight argument.
        transfer_arguments = (arguments[0], weights[0], *arguments[4:])
    else:
        glu = node.op == "nn.dense_matmul_glu"
        family = "dense_matmul_glu" if glu else "dense_matmul"
        contract = {"fusion": "none"} if glu else {"epilogue": "none"}
        implementations = catalog.find(family, input_kind="packed", packed_layout=layout, **contract)
        weights, outputs = arguments[1:3] if glu else arguments[1:2], (node.type,)
        transfer_arguments = arguments
        # Keep the configurable packing geometry for existing BF16 rules.
        # FP16 can only use layouts with a matching target implementation.
        if not implementations and all(
                getattr(value.dtype, "elem_type", value.dtype) != DType.FLOAT16 for value in weights):
            return True
    if any(
            getattr(value.dtype, "elem_type", value.dtype) == DType.FLOAT16
            and (origin := _parameter_transform_origin(module.node_map[name], module)).op == "builtin.var"
            and origin.id not in constant_values()
            for name, value in zip(node.inputs[1:1 + len(weights)], weights, strict=True)):
        return False
    return any(
        target.capability.supports(impl.requires)
        and not impl.contract.get("requires_dynamic_mesh")
        and (program_kind != "ordinary"
             or not {"cooperative_grid", "grid_sync"}.intersection(impl.requires)
             and not impl.facts.get("internal_grid_barriers"))
        and impl.contract.get("required_local_rows", rows) == rows
        and (rows == 1 or impl.transfer_pipeline is None
             or impl.contract.get("supports_local_row_loop") or impl.contract.get("supports_local_row_tile"))
        and (node.attrs.get("reduction_order", "relaxed") == "relaxed" or impl.facts.get("ordered_mma_accumulation"))
        and impl.supports_projection_dtypes(arguments[0], weights, outputs)
        and transfer_dtype_mismatch(impl, transfer_arguments) is None
        for impl in implementations
    )


def _can_decompose_qkv(node, module):
    return node.op == "nn.qkv_parallel_linear" and all(
        isinstance(module.node_map[value].type, NoneType) for value in node.inputs[7:]
    )


def _decompose_logical_qkv(node, module):
    lhs, *operands = (module.node_map[value] for value in node.inputs[:7])
    weights, biases = operands[:3], operands[3:]
    assert isinstance(node.type, TupleType)
    helpers, outputs = [], []
    for role, weight, bias, result in zip("qkv", weights, biases, node.type.fields, strict=True):
        prefix = f"{node.id}.{role}"
        transpose_b = weight.op == "tensors.permute" and tuple(weight.attrs["axes"]) == (1, 0)
        if transpose_b:
            weight = module.node_map[weight.inputs[0]]
        projected = make_node("math.matmul", prefix, (lhs, weight), {
            "transpose_b": transpose_b, "reduction_order": node.attrs.get("reduction_order", "relaxed"),
        }, node.metadata)
        helpers.append(projected)
        if not isinstance(bias.type, NoneType):
            if bias.type.dtype != lhs.type.dtype:
                bias = make_node("tensors.cast", f"{prefix}.bias_cast", (bias,),
                                 {"dtype": lhs.type.dtype}, node.metadata)
                helpers.append(bias)
            bias = make_node("tensors.broadcast_to", f"{prefix}.bias_broadcast", (bias,),
                             {"shape": projected.type.shape}, node.metadata)
            helpers.append(bias)
            projected = make_node("math.add", f"{prefix}.biased", (projected, bias), {}, node.metadata)
            helpers.append(projected)
        if projected.type.dtype != result.dtype:
            projected = make_node(
                "tensors.cast", f"{prefix}.cast", (projected,), {"dtype": result.dtype}, node.metadata
            )
            helpers.append(projected)
        outputs.append(projected)
    return RewriteResult(make_node("builtin.tuple", node.id, outputs, {}, node.metadata), tuple(helpers))


def _product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _parameter_transform_source(weight: Node, module: IRModule) -> str:
    """Trace an imported [N,K] transpose back to a reusable formal.

    That transpose is part of the offline physical-weight recipe.  Using the
    formal as the transform source lets LiftParameterConstantTransforms move
    transpose and packing together to each call actual.
    """

    current = _parameter_transform_origin(weight, module)
    if current.op == "builtin.var" and "function_parameter" in current.metadata:
        return current.id
    return weight.id


def _is_offline_parameter_transform(node_id: str, module: IRModule) -> bool:
    origin = _parameter_transform_origin(module.node_map[node_id], module)
    return origin.op == "builtin.weight" or (origin.op == "builtin.var" and "function_parameter" in origin.metadata)


def _parameter_transform_origin(weight: Node, module: IRModule) -> Node:
    current = weight
    seen: set[str] = set()
    while (current.id not in seen and current.op in {
            "tensors.pack",
            "tensors.pad",
            "tensors.permute",
            "tensors.reshape",
            "tensors.slice",
            "tensors.slice_to_shape",
            "tensors.unpack",
    } and len(current.inputs) == 1 and current.effect.is_pure):
        seen.add(current.id)
        current = module.node_map[current.inputs[0]]
    return current


__all__ = ["FttPackingPolicy"]
