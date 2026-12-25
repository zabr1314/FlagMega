# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend Triton implementation catalog."""

from dataclasses import replace
from itertools import product

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import TritonImplementation


def _ascend_split_n_fp32_gemv_implementations():
    return tuple(
        TritonImplementation(
            id=f"tir.dense_matmul.ascend_split_n_gemv_tn{tile_n}_bk{block_k}",
            family="dense_matmul",
            variant="split_n_gemv",
            parameters={"tile_n": tile_n, "block_k": block_k, "compute_num_warps": 4},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
                "required_input_dtype": "float32",
                "required_output_dtype": "float32",
                "transpose_b": True,
                "supports_task_launch_recipe": True,
                "requires_dynamic_mesh": True,
            },
            facts={"portable_triton": True},
        )
        for tile_n, block_k in product((4, 8, 16), (256, 512))
    )


def _ascend_rounded_gemv_implementations():
    return tuple(
        TritonImplementation(
            "tir.dense_matmul.ascend_rounded_gemv" + (f"_tn{tile}" if tile > 1 else ""),
            "dense_matmul", "warp_gemv", {"tile_n": tile, "compute_num_warps": 4},
            contract={"architecture": "c220"},
        )
        for tile in (1, 2, 4, 8, 16)
    )


def _routed_bank_implementation(family, tile_n, blk_blocks, *, hoist_x=False, num_stages=1, planar=False,
                                buffered=False, weighted_routes=False):
    variant = "q4_0_planar" if planar else "q4_0_persistent"
    identifier = f"tir.{family}.{variant}"
    if buffered:
        identifier += "_buffered"
    return TritonImplementation(
        identifier, family, variant,
        {"tile_n": tile_n, "blk_blocks": blk_blocks, "hoist_x": hoist_x,
         "compute_num_warps": 1, "persistent_grid": True, "num_stages": num_stages,
         **({"weighted_routes": True} if weighted_routes else {}),
         **({"planar_q4_0": True} if planar else {}),
         **({"ascend_num_stages": num_stages} if buffered else {})},
        {"architecture": "c220", "weight_encoding": "Q4_0",
         "k_alignment": blk_blocks * 32 if buffered else 32, "masked_rows": True},
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip"},
    )


def _scheduled_routed_bank(implementation, tile_n, blk_blocks, stages, schedule, *, fp16=False):
    return replace(
        implementation, id=f"{implementation.id}_{schedule}" + ("_f16" if fp16 else ""),
        parameters={
            **implementation.parameters, "tile_n": tile_n, "blk_blocks": blk_blocks,
            "planar_q4_0_tile_n": tile_n, "num_stages": stages, "ascend_num_stages": stages,
            "routed_schedule": schedule, "planar_q4_0_fp16_codes": fp16,
        },
        contract={**implementation.contract, "k_alignment": blk_blocks * 32, "masked_rows": False},
    )


def ascend_triton_implementation_model(capability, *, weighted_route_cores):
    model = portable_triton_implementation_model()
    split_n_gemv = _ascend_split_n_fp32_gemv_implementations()
    use_weighted_routes = capability.vector_core_num == weighted_route_cores
    buffered_routed = (
        _routed_bank_implementation("routed_bank_gate_up", 8, 32, planar=True, buffered=True,
                                    hoist_x=True, num_stages=2),
        _routed_bank_implementation("routed_bank_down", 32 if use_weighted_routes else 64, 8,
                                    planar=True, buffered=True, hoist_x=True, num_stages=2,
                                    weighted_routes=use_weighted_routes),
    )
    # Both c220 routed projections use 64 rows and 8 Q4_0 groups.
    # The replay medians favored one stage for gate/up and two for down.
    tiled_routed = tuple(
        replace(implementation, id=f"{implementation.id}_kmajor",
                parameters={**implementation.parameters, "tile_n": 64, "blk_blocks": 8,
                            "planar_q4_0_tile_n": 64, "num_stages": stages, "ascend_num_stages": stages},
                contract={**implementation.contract, "k_alignment": 256, "masked_rows": False})
        for implementation, stages in zip(buffered_routed, (1, 2), strict=True)
        if use_weighted_routes
    )
    scheduled_routed = (
        _scheduled_routed_bank(buffered_routed[0], 256, 2, 1, "split_k"),
        _scheduled_routed_bank(buffered_routed[0], 256, 2, 1, "split_k", fp16=True),
        _scheduled_routed_bank(buffered_routed[1], 128, 4, 1, "per_route"),
    )
    routed = (
        *scheduled_routed,
        *tiled_routed,
        *buffered_routed,
        _routed_bank_implementation("routed_bank_gate_up", 8, 32, planar=True),
        _routed_bank_implementation("routed_bank_down", 32, 8, planar=True),
        _routed_bank_implementation("routed_bank_gate_up", 32, 4, hoist_x=True),
        _routed_bank_implementation("routed_bank_down", 16, 8, num_stages=2),
    )
    shared = tuple(
        TritonImplementation(
            f"tir.{family}.q4_0_planar", family, "q4_0_planar",
            {"planar_q4_0": True, "vector_cores": capability.vector_core_num, "compute_num_warps": 4,
             **({"inject_ctas": capability.vector_core_num} if family == "gated_residual_inject" else {})},
            {"weight_encoding": "Q4_0"},
        )
        for family in ("swiglu_block_scaled_matmul", "gated_residual_inject")
    )
    routing = tuple(
        TritonImplementation(
            f"tir.staged_routing.vector_topk{tile}", "staged_routing", "vector_topk",
            {"elements_per_program": tile}, {"indexing": "local", "single_row_softmax": True},
        )
        for tile in (128, 256, 512)
    ) + (
        TritonImplementation(
            "tir.staged_routing.ascend_router_topk", "staged_routing", "router_topk",
            {"elements_per_program": 256, "router_tile_n": 8, "router_block_k": 512, "router_k": 2048},
            {"indexing": "local", "fused_projection": True},
        ),
    )
    local = (
        TritonImplementation("tir.hyper_inject.ascend_tiles", "hyper_inject", "ascend_tiles",
                             {"elements_per_program": 256, "vector_cores": capability.vector_core_num}),
        TritonImplementation("tir.hc_pre_collapse.ascend_tiles", "hc_pre_collapse", "local",
                             {"elements_per_program": 128}, contract={"cap_vector_tasks": True},
                             facts={"internal_grid_barriers": 0, "launch_geometry": {"num_warps": (4,)}}),
        *(TritonImplementation(
            f"tir.{variant}.c220", family, variant,
            {"elements_per_program": 16, "vector_cores": capability.vector_core_num,
             "ascend_num_stages": 1, "ascend_multibuffer": variant == "norm_down_gate"},
            facts={"internal_grid_barriers": 0, "launch_geometry": {"num_warps": (4,)}},
        ) for family, variant in (("hc_pre_norm", "norm_down_gate"), ("hc_pre_collapse", "up_collapse"))),
        *routing,
        TritonImplementation(
            "tir.block_fp8.ascend_simt", "block_fp8", "simt", {"tile_n": 4}, contract={"weight_storage": "gguf"}
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_small_block",
            "block_fp8",
            "simt",
            {"tile_n": 32},
            contract={"weight_storage": "gguf", "weight_encodings": ("Q4_0", "Q8_0")},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_wide_proj",
            "block_fp8",
            "simt",
            {"tile_n": 16, "wide_schedule": "proj", "persistent_ascend": True, "hc_epilogue_fusion": True},
            contract={"weight_storage": "gguf", "weight_encodings": ("Q4_0", "Q8_0"), "max_output_width": 65535},
        ),
        *_ascend_rounded_gemv_implementations(),
        TritonImplementation("tir.greedy_sample.local_argmax", "greedy_sample", "distributed_argmax",
                             {"vocab_tile": 1024, "single_owner": True},
                             {"tie_break": "lowest_index", "single_owner": True}),
        TritonImplementation(
            "tir.greedy_sample.ascend_two_phase_greedy_argmax", "greedy_sample", "distributed_argmax",
            {"vocab_tile": 4096, "single_owner": True},
            {"tie_break": "lowest_index", "single_owner": True, "ascend_two_phase": True},
        ),
        TritonImplementation("tir.update_paged_attention_kv_cache.decode_local",
                             "update_paged_attention_kv_cache", "decode_local", {"elements_per_program": 256},
                             {"mode": "decode", "single_owner_ordinary": True}),
        TritonImplementation("tir.gdn_convolution.local", "gdn_convolution", "persistent", {"tile_channels": 128}),
        TritonImplementation("tir.gdn_convolution.ascend_contiguous", "gdn_convolution", "contiguous",
                             {"tile_channels": 128}),
        TritonImplementation("tir.gdn_recurrent.local", "gdn_recurrent", "persistent",
                             {"tile_state": (128, 4), "projection_tile": 128}),
        *(TritonImplementation(f"tir.gdn_recurrent.ascend_contiguous{suffix}", "gdn_recurrent", "contiguous",
                              {"tile_state": (128, tile), "projection_tile": 1024, "num_stages": stages})
          for suffix, tile, stages in (
              ("_s2", 32, 2), ("_v64_s2", 64, 2), ("", 32, 1), ("_v64", 64, 1), ("_v128", 128, 1),
          )),
        *(TritonImplementation(
            f"tir.gdn_recurrent.ascend_split_v{suffix}", "gdn_recurrent", "contiguous",
            {"tile_state": (128, 128), "projection_tile": 1024, "num_stages": 1,
             "gdn_split_v": True, "gdn_q4_gates": True, "gdn_prepare_heads": prepare},
        ) for suffix, prepare in (("", False), ("_prepare", True))),
        # Prefer the fused Q4_0 gate path. Split-V remains selectable where
        # avoiding duplicated state or projection work pays for extra launches.
        TritonImplementation(
            "tir.gdn_recurrent.ascend_q4_gates", "gdn_recurrent", "contiguous",
            {"tile_state": (128, 128), "projection_tile": 1024, "num_stages": 1, "gdn_q4_gates": True},
        ),
        TritonImplementation("tir.qsa_indexer.decode_phased", "qsa_indexer", "decode_phased",
                             {"groups_per_tile": 16, "score_tasks": capability.vector_core_num,
                              "compute_num_warps": 4}, {"mode": "decode", "single_owner_ordinary": True},
                             facts={"phased_qsa": True, "internal_grid_barriers": 0}),
        TritonImplementation("tir.rms_norm_rope.decode", "rms_norm_rope", "decode",
                             {"num_warps": 4, "vector_cores": capability.vector_core_num}, {"mode": "decode"},
                             facts={"whole_head_cta": True, "internal_grid_barriers": 0}),
        TritonImplementation("tir.dsa_paged_attention.gqa_split_kv", "dsa_paged_attention", "gqa_split_kv",
                             {"decode_schedule": "gqa_split_kv", "split_tile": 64, "q_group_max": 8,
                              "d_chunk": 128, "partial_warps": 4, "num_warps": 4,
                              "cube_cores": capability.cube_core_num, "ascend_cube_tile": 64,
                              "ascend_attention_options": {
                                  "enable_ubuf_saving": True, "enable_hivm_auto_cv_balance": True,
                                  "set_workspace_multibuffer": 2, "multibuffer": False, "num_stages": 2,
                              }}, {"mode": "decode"},
                             facts={"whole_head_cta": True, "phased_whole_head": True,
                                    "internal_grid_barriers": 0}),
        TritonImplementation(
            "tir.block_fp8.ascend_vocab_gemv", "block_fp8", "simt",
            {"tile_n": 16, "wide_schedule": "vocab", "ascend_num_stages": 2, "persistent_ascend": True},
            contract={"weight_encodings": ("Q4_0", "Q8_0"), "min_output_width": 65536},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_planar_q4_0_gemv", "block_fp8", "simt",
            {"tile_n": 64, "tile_k": 256, "wide_schedule": "vocab", "planar_q4_0": True,
             "ascend_num_stages": 1, "persistent_ascend": True},
            contract={"weight_encodings": ("Q4_0",), "min_output_width": 65536},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_tiled_planar_q4_0_gemv", "block_fp8", "simt",
            {"tile_n": 512, "tile_k": 32, "wide_schedule": "vocab", "planar_q4_0": True,
             "ascend_num_stages": 2, "persistent_ascend": True, "planar_q4_0_tail_n": 64},
            contract={"weight_encodings": ("Q4_0",), "min_output_width": 65536,
                      "weight_layout": "tiled_transposed"},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_split_k_planar_q4_0_gemv", "block_fp8", "simt",
            {"tile_n": 512, "tile_k": 32, "wide_schedule": "vocab", "planar_q4_0": True,
             "ascend_num_stages": 1, "persistent_ascend": True, "planar_q4_0_split_k": True},
            contract={"weight_encodings": ("Q4_0",), "min_output_width": 65536,
                      "weight_layout": "tiled_transposed_f16_codes"},
        ),
    )
    implementations = (*routed, *shared, *local, *split_n_gemv, *(
        impl for impl in model.implementations
        if capability.supports(impl.requires)
        and not impl.facts.get("host_tensor_descriptor")
        and not impl.facts.get("requires_tle_gpu")
    ))
    active_ids = {impl.id for impl in implementations}
    preferences = {}
    for family, candidates in model.preferences.items():
        active = tuple(candidate for candidate in candidates if candidate in active_ids)
        if active:
            preferences[family] = active
    for impl in (*reversed(routed), *local):
        preferences[impl.family] = (impl.id, *preferences.get(impl.family, ()))
    # Order by median device time in the c220 FP32 GEMV sweep.
    preferences["dense_matmul"] = (
        "tir.dense_matmul.ascend_split_n_gemv_tn8_bk512",
        "tir.dense_matmul.ascend_split_n_gemv_tn8_bk256",
        "tir.dense_matmul.ascend_split_n_gemv_tn16_bk512",
        "tir.dense_matmul.ascend_split_n_gemv_tn16_bk256",
        "tir.dense_matmul.ascend_split_n_gemv_tn4_bk512",
        "tir.dense_matmul.ascend_split_n_gemv_tn4_bk256",
        *preferences["dense_matmul"],
    )
    return replace(model, name="ascend-c220/v1", implementations=implementations, preferences=preferences)
