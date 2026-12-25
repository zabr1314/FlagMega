# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register builtin encoders and lower bufferized Triton call operands."""

from functools import partial

from flagmega.abi.package.call_encoding import call_metadata, encoder_arguments
from flagmega.codegen.triton.families.static_tensor import FAMILIES, NVFP4_FAMILIES
from flagmega.codegen.triton.renderers.attention.attention import (
    _cache_update_call,
    _dsa_indexer_call,
    _dsa_paged_attention_call,
    _gather_reduce_qkv_statistics_call,
    _gqa_decode_attn_call,
    _ordinary_paged_attention_call,
    _paged_attention_combine_call,
    _paged_attention_gated_combine_call,
    _paged_attention_partial_call,
    _qkv_rope_with_cache_call,
    _qsa_indexer_call,
    _rms_norm_rope_call,
    _rope_call,
    _rotary_embedding_call,
    packed_qkv_cache_front_call,
)
from flagmega.codegen.triton.renderers.attention.attention import (
    _encode_qkv_rope_with_cache as _encode_qkv_rope_with_cache,
)
from flagmega.codegen.triton.renderers.attention.mla import mla_projection_call
from flagmega.codegen.triton.renderers.attention.platforms.nvidia.sm90.pdl_frontend import (
    rms_qkv_proj_call,
    rope_kv_cache_gqa_decode_call,
)
from flagmega.codegen.triton.renderers.attention.ragged import (
    ragged_kv_update_call,
    ragged_paged_attention_call,
    rotary_positions_call,
)
from flagmega.codegen.triton.renderers.common import (
    _FAMILY_ENCODERS,
    _ascend_encoder_arguments,
    _bind_explicit_task_recipe,
    _bind_rendered_operands,
    bind_active_shape,
    register_family_encoder,
    supports_vectorized_q8,
)
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS as _MAX_OWNER_LOCAL_ROWS,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain as _access_in_result_domain,
)
from flagmega.codegen.triton.renderers.common import (
    _bind_transfer_pipeline_parameters as _bind_transfer_pipeline_parameters,
)
from flagmega.codegen.triton.renderers.common import (
    _buffer as _buffer,
)
from flagmega.codegen.triton.renderers.common import (
    _buffers as _buffers,
)
from flagmega.codegen.triton.renderers.common import (
    _call_metadata as _call_metadata,
)
from flagmega.codegen.triton.renderers.common import (
    _call_runtime_arguments as _call_runtime_arguments,
)
from flagmega.codegen.triton.renderers.common import (
    _encoder_arguments as _encoder_arguments,
)
from flagmega.codegen.triton.renderers.common import (
    _next_power_of_two as _next_power_of_two,
)
from flagmega.codegen.triton.renderers.common import (
    _parameter as _parameter,
)
from flagmega.codegen.triton.renderers.common import (
    _pointer as _pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _same_suffix_local_mapping as _same_suffix_local_mapping,
)
from flagmega.codegen.triton.renderers.common import (
    _scalar_expression as _scalar_expression,
)
from flagmega.codegen.triton.renderers.common import (
    _scalar_last_axis_domain as _scalar_last_axis_domain,
)
from flagmega.codegen.triton.renderers.common import (
    _scalar_local_domain as _scalar_local_domain,
)
from flagmega.codegen.triton.renderers.common import (
    _static_shape as _static_shape,
)
from flagmega.codegen.triton.renderers.common import (
    _triton_dtype as _triton_dtype,
)
from flagmega.codegen.triton.renderers.common import (
    _unflattened_coordinates as _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _boxing_call,
    _exclusive_participation_active,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active as _canonical_writer_active,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _compact_source_coordinates as _compact_source_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _cross_chip_partial_source as _cross_chip_partial_source,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _distributed_unique_writer_active as _distributed_unique_writer_active,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _linear_owner_expression as _linear_owner_expression,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _mesh_coordinate as _mesh_coordinate,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _partial_group_owner_expression as _partial_group_owner_expression,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _partial_group_owner_expression_for_axes as _partial_group_owner_expression_for_axes,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _physical_component_owner as _physical_component_owner,
)
from flagmega.codegen.triton.renderers.elementwise.elementwise import (
    _elementwise_call,
)
from flagmega.codegen.triton.renderers.elementwise.elementwise import (
    _repack_vector_coordinates as _repack_vector_coordinates,
)
from flagmega.codegen.triton.renderers.elementwise.reduce_sum import reduce_sum_call
from flagmega.codegen.triton.renderers.elementwise.softmax import softmax_call
from flagmega.codegen.triton.renderers.elementwise.top_k import top_k_call
from flagmega.codegen.triton.renderers.embedding import _embedding_call
from flagmega.codegen.triton.renderers.matmul.interleaved_projection import interleaved_projection_call
from flagmega.codegen.triton.renderers.matmul.matmul import (
    _dense_matmul_call,
    _dense_matmul_glu_call,
    _qkv_parallel_linear_call,
)
from flagmega.codegen.triton.renderers.matmul.matmul import (
    _dense_matmul_norm_stats_call as _dense_matmul_norm_stats_call,
)
from flagmega.codegen.triton.renderers.matmul.matmul import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.codegen.triton.renderers.matmul.partitioned_linear import partitioned_linear_call
from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import sm90_pdl_gemv_call
from flagmega.codegen.triton.renderers.matmul.split_k_dense_glu import split_k_dense_glu_call
from flagmega.codegen.triton.renderers.moe import (
    fp32_router_logits_call,
    routed_bank_down_call,
    routed_bank_gate_up_call,
    routing_call,
    sparse_experts_down_call,
    sparse_experts_gate_up_call,
    sparse_experts_routes_call,
)
from flagmega.codegen.triton.renderers.moe.group_routes import group_routes_call
from flagmega.codegen.triton.renderers.moe.native_routed_experts import routed_experts_call
from flagmega.codegen.triton.renderers.moe.quantized_decode import _quantized_moe_decode_call
from flagmega.codegen.triton.renderers.norm.l2_normalization import l2_normalization_call
from flagmega.codegen.triton.renderers.norm.norm import (
    _add_norm_stats_call,
    _canonical_norm_stats_execution_active,
    _gated_norm_apply_call,
    _gather_reduce_add_norm_apply_call,
    _gather_reduce_add_norm_stats_call,
    _gather_reduce_norm_apply_call,
    _norm_apply_call,
    _norm_stats_call,
    _rms_norm_call,
    _sm120_norm_q8_call,
)
from flagmega.codegen.triton.renderers.norm.vectorized_add_norm_stats import vectorized_add_norm_stats_call
from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul import (
    _block_fp8_call,
    _gated_block_fp8_call,
    _matmul_glu_call,
    _q6_k_q8_1_prepare_call,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul import (
    _iq4_projection_alignment as _iq4_projection_alignment,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul import (
    _iq4_schedule_context as _iq4_schedule_context,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul import (
    _scaled_accumulation_mode as _scaled_accumulation_mode,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.partitioned_linear import (
    partitioned_block_scaled_linear_call,
)
from flagmega.codegen.triton.renderers.quantized.block_fp8.swiglu import (
    swiglu_block_scaled_matmul_call,
)
from flagmega.codegen.triton.renderers.quantized.platforms.nvidia.sm120.projection import (
    dense_projection_call,
    sm120_projection_call,
)
from flagmega.codegen.triton.renderers.recurrent import (
    _gdn_convolution_call,
    _gdn_fused_q8_call,
    _gdn_recurrent_call,
    _ple_gate_call,
    _ple_gated_norm_call,
    _ple_grouped_gate_call,
    _ple_short_conv_call,
    delta_rule_block_update_call,
    delta_rule_chunk_fixup_call,
    delta_rule_chunk_transfer_call,
    delta_rule_coefficients_call,
    delta_rule_gates_call,
    delta_rule_log_prefix_call,
    kda_convolution_call,
    kda_gated_recurrent_call,
    kda_input_projection_call,
    kda_recurrent_call,
)
from flagmega.codegen.triton.renderers.recurrent.hc_gate_scale import _hc_gate_scale_call
from flagmega.codegen.triton.renderers.recurrent.ple_convolution import _ple_convolution_call
from flagmega.codegen.triton.renderers.recurrent.ragged import ragged_gdn_convolution_call, ragged_gdn_recurrent_call
from flagmega.codegen.triton.renderers.residual import (
    TOKEN_ROWS_VARIANTS,
    gated_residual_inject_call,
    hc_pre_collapse_call,
    hc_pre_down_gate_call,
    hc_pre_norm_call,
    hyper_inject_call,
    mhc_post_call,
    mhc_pre_call,
    token_rows_call,
)
from flagmega.codegen.triton.renderers.sampling import _greedy_sample_call
from flagmega.codegen.triton.renderers.tensor import (
    broadcast_to_call,
    concat_call,
    gather_call,
    tensor_transform_call,
    vector_relayout_call,
)
from flagmega.codegen.triton.renderers.tensor.static_tensor import static_tensor_call
from flagmega.codegen.triton.renderers.tensor.tensor_transform import gather_rows_call
from flagmega.errors import CodegenError

_FAMILY_ENCODERS.update(dict.fromkeys(FAMILIES, static_tensor_call))
_FAMILY_ENCODERS.update(dict.fromkeys(NVFP4_FAMILIES, sm120_projection_call))


def _with_token_rows(renderer):
    """The family's renderer, except for its joined prefill rows."""
    return lambda raw: token_rows_call(raw) if raw["variant"] in TOKEN_ROWS_VARIANTS else renderer(raw)


_FAMILY_ENCODERS.update({
    "dense_projection": dense_projection_call,
    "sm90_pdl_gemv": sm90_pdl_gemv_call,
    "split_k_dense_glu": split_k_dense_glu_call,
    "delta_rule_coefficients": delta_rule_coefficients_call,
    "delta_rule_log_prefix": delta_rule_log_prefix_call,
    "delta_rule_block_update": delta_rule_block_update_call,
    "delta_rule_chunked_block_update": delta_rule_block_update_call,
    "delta_rule_chunk_transfer": delta_rule_chunk_transfer_call,
    "delta_rule_chunk_fixup": delta_rule_chunk_fixup_call,
    "delta_rule_gates": delta_rule_gates_call,
    "l2_normalization": l2_normalization_call,
    "pack": vector_relayout_call,
    "concat": concat_call,
    "broadcast_to": broadcast_to_call,
    "softmax": softmax_call,
    "reduce_sum": reduce_sum_call,
    "fp32_router_logits": fp32_router_logits_call,
    "routed_bank_gate_up": routed_bank_gate_up_call,
    "routed_bank_down": routed_bank_down_call,
    "routed_experts": routed_experts_call,
    "top_k": top_k_call,
    "staged_routing": lambda raw: group_routes_call(raw) if raw["variant"] == "group_routes" else routing_call(raw),
    "kda_convolution": kda_convolution_call,
    "kda_recurrent_core": kda_recurrent_call,
    "kda_gated_recurrent_core": kda_gated_recurrent_call,
    "mhc_pre": mhc_pre_call,
    "mhc_post": mhc_post_call,
    "sparse_experts_gate_up": sparse_experts_gate_up_call,
    "sparse_experts_down": sparse_experts_down_call,
    "partitioned_sparse_experts_down": sparse_experts_down_call,
    "sparse_experts_dispatch": sparse_experts_routes_call,
    "sparse_experts_weighted_sum": sparse_experts_routes_call,
    "unpack": vector_relayout_call,
    "pad": tensor_transform_call,
    "slice": tensor_transform_call,
    "gather": gather_call,
    "embedding": _embedding_call,
    "rms_norm": _rms_norm_call,
    "block_fp8": _block_fp8_call,
    "q6_k_q8_1_prepare": _q6_k_q8_1_prepare_call,
    "gated_block_fp8": _gated_block_fp8_call,
    "hc_pre_norm": hc_pre_norm_call,
    "hc_pre_down_gate": hc_pre_down_gate_call,
    "hc_pre_collapse": hc_pre_collapse_call,
    "hyper_inject": _with_token_rows(hyper_inject_call),
    "swiglu_block_scaled_matmul": swiglu_block_scaled_matmul_call,
    "gated_residual_inject": gated_residual_inject_call,
    "interleaved_projection": interleaved_projection_call,
    "distributed_boxing": _boxing_call,
    "rotary_positions": rotary_positions_call,
    "ragged_kv_update": ragged_kv_update_call,
    "ragged_paged_attention": ragged_paged_attention_call,
    "ragged_gdn_convolution": ragged_gdn_convolution_call,
    "ragged_gdn_recurrent": ragged_gdn_recurrent_call,
    "gather_rows": gather_rows_call,
    "gdn_convolution": _gdn_convolution_call,
    "ple_convolution": _ple_convolution_call,
    "hc_gate_scale": _hc_gate_scale_call,
    "gdn_recurrent": _gdn_recurrent_call,
    "add_norm_stats": _add_norm_stats_call,
    "add_rms_norm_q8": _sm120_norm_q8_call,
    "norm_apply_q8": _sm120_norm_q8_call,
    "dual_rms_norm_q8": _sm120_norm_q8_call,
    "vectorized_add_norm_stats": vectorized_add_norm_stats_call,
    "gather_reduce_add_norm_stats": _gather_reduce_add_norm_stats_call,
    "gather_reduce_add_norm_apply": _gather_reduce_add_norm_apply_call,
    "gather_reduce_norm_apply": _gather_reduce_norm_apply_call,
    "norm_apply": _norm_apply_call,
    "gated_norm_apply": _gated_norm_apply_call,
    "matmul_glu": _matmul_glu_call,
    "quantized_moe_decode": _quantized_moe_decode_call,
    "elementwise": _elementwise_call,
    "norm_stats": _norm_stats_call,
    "dense_matmul": _dense_matmul_call,
    "dense_matmul_glu": _dense_matmul_glu_call,
    "qkv_parallel_linear": _qkv_parallel_linear_call,
    "qkv_rope_with_cache": _qkv_rope_with_cache_call,
    "packed_qkv_cache_front": packed_qkv_cache_front_call,
    "gather_reduce_qkv_rope_with_cache": _gather_reduce_qkv_statistics_call,
    "rotary_embedding": _rotary_embedding_call,
    "rope": _rope_call,
    "update_paged_attention_kv_cache": _cache_update_call,
    "update_paged_attention_kv_cache_pair": _cache_update_call,
    "gdn_fused_q8": _gdn_fused_q8_call,
    "gqa_decode_attn": _gqa_decode_attn_call,
    "rms_qkv_proj": rms_qkv_proj_call,
    "rope_kv_cache_gqa_decode": rope_kv_cache_gqa_decode_call,
    "paged_attention_split": _ordinary_paged_attention_call,
    "paged_attention_partial": _paged_attention_partial_call,
    "paged_attention_combine": _paged_attention_combine_call,
    "paged_attention_gated_combine": _with_token_rows(_paged_attention_gated_combine_call),
    "qsa_indexer": _qsa_indexer_call,
    "ple_gate": _ple_gate_call,
    "ple_short_conv": _ple_short_conv_call,
    "ple_grouped_gate": _ple_grouped_gate_call,
    "ple_gated_norm": _ple_gated_norm_call,
    "dsa_indexer": _dsa_indexer_call,
    "dsa_paged_attention": _dsa_paged_attention_call,
    "rms_norm_rope": _with_token_rows(_rms_norm_rope_call),
    "mla_projection": mla_projection_call,
    "kda_input_projection": kda_input_projection_call,
    "partitioned_linear": partitioned_linear_call,
    "partitioned_block_scaled_linear": partitioned_block_scaled_linear_call,
    "greedy_sample": _greedy_sample_call,
})


def prepare_kernel_calls(
    raw_calls,
    *,
    function_name: str,
    readonly_device_views=None,
    owned_pool_origins=None,
    platform=None,
    runtime_dimensions=None,
    target_capability=None,
) -> list[dict[str, object]]:
    """Lower bufferized PrimFunction calls to structured template operands."""

    calls: list[dict[str, object]] = []
    for ordinal, raw in enumerate(raw_calls):
        call = call_metadata(raw, function_name, ordinal)
        family = call["family"]
        if family in {"q8_1_prepare", "iq4_q8_projection", "iq4_q8_glu", "iq4_q8_interleaved"}:
            from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.dispatch import register
            register()
        if family.startswith("routed_experts_"):
            from flagmega.codegen.triton.renderers.moe.routed import register
            register()
        encoder = _FAMILY_ENCODERS.get(family)
        if encoder is None and family in {
            "iq4_streaming_projection", "iq4_streaming_glu", "iq4_streaming_interleaved"
        }:
            from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.streaming import encode_default
            encoder = partial(encode_default, interleaved_call=interleaved_projection_call)
        if encoder is None:
            raise CodegenError(f"TIR call {call['call']!r} has no renderer for {family}/{call['variant']}.")
        encoder_raw = encoder_arguments(raw, family, owned_pool_origins, readonly_device_views)
        if runtime_dimensions:
            encoder_raw = {
                **encoder_raw,
                **{
                    group: [
                        {**parameter, "buffers": [
                            {**binding, "abi": bind_active_shape(binding["abi"], runtime_dimensions)}
                            for binding in parameter["buffers"]
                        ]}
                        for parameter in encoder_raw[group]
                    ]
                    for group in ("inputs", "outputs", "workspaces")
                },
            }
            call["arguments"].extend(runtime_dimensions.values())
            call["signature"] = ", ".join(call["arguments"])
        if platform == "iluvatar" and runtime_dimensions:
            encoder_raw = {**encoder_raw, "corex_dynamic": True}
        if family in {
            "sparse_experts_gate_up", "sparse_experts_down", "sparse_experts_dispatch", "sparse_experts_weighted_sum",
        } and "task_mapping" in raw["parameters"]:
            encoder_raw = {**encoder_raw, "platform": platform}
        if family == "dsa_paged_attention" and (
            raw["parameters"].get("corex_decode_heads") is True
            or raw["variant"] == "bi_v150_decode_phased"
        ):
            encoder_raw = {**encoder_raw, "platform": platform}
        if platform == "iluvatar" and (
            family in {
                "dense_matmul", "elementwise", "reduce_sum", "gdn_convolution", "gdn_recurrent", "slice",
                "norm_stats", "norm_apply", "staged_routing",
            }
            and "task_mapping" in raw["parameters"]
        ):
            encoder_raw = {**encoder_raw, "platform": platform}
        if platform == "ascend":
            encoder_raw = _ascend_encoder_arguments(encoder_raw)
            if target_capability is not None:
                encoder_raw = {**encoder_raw, "target_capability": target_capability}
        elif platform is not None:
            encoder_raw = {**encoder_raw, "platform": platform}
        call.update(encoder(encoder_raw))
        _bind_explicit_task_recipe(call, raw)
        call["participation_active"] = _exclusive_participation_active(raw)
        norm_owner = (_canonical_norm_stats_execution_active(raw, call)
                      if encoder is _norm_stats_call else None)
        if norm_owner is not None:
            participation = call["participation_active"]
            call["participation_active"] = (
                norm_owner if participation == "True" else participation
                if norm_owner in {"True", participation}
                else f"({participation}) & ({norm_owner})"
            )
        _bind_rendered_operands(call, raw, family)
        calls.append(call)
    return calls
__all__ = ["prepare_kernel_calls", "register_family_encoder", "supports_vectorized_q8"]
