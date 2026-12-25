# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend hardware geometry and launch parameter contracts."""

from collections.abc import Mapping

from flagmega.errors import CodegenError

ASCEND_BYTE_EMBEDDING_TILE = 8192
ASCEND_GDN_CORE_ROWS_PER_LINE = 32 // 4


def ascend_small_block_tile_n(width: int, base_tile_n: int, vector_cores: int) -> int:
    """Choose the widest tile that provides work for every vector core."""
    return max((tile for tile in (base_tile_n, 16, 8, 4, 2, 1)
                if -(-width // tile) >= vector_cores), default=1)


def ascend_wide_proj_geometry(width: int, parameters, vector_cores: int) -> tuple[int, int]:
    tile = parameters.get("planar_q4_tile_n")
    if tile is None:
        tile = ascend_small_block_tile_n(width, parameters["tile_n"], vector_cores)
    tasks = -(-width // tile)
    if splits := parameters.get("planar_q4_inline_splits"):
        # CANN schedules logical vector programs in waves over the AIVs.
        return tile, tasks * splits
    if parameters.get("persistent_ascend"):
        tasks = min(tasks, vector_cores)
    return tile, tasks


def ascend_inline_f16_projection_geometry(n: int, k: int, cores: int) -> tuple[int, int] | None:
    """Choose a whole-tile AIV schedule for an underfilled FP16-code projection."""
    tile = 512
    tiles, tail = divmod(n, tile)
    groups = k // 32
    if tail or not 0 < tiles < cores or groups < 64:
        return None
    wave_splits, remainder = divmod(cores, tiles)
    # Fill one balanced wave when it gives each tile at least three AIVs.
    # Otherwise use short, equal K slices to keep several waves in flight.
    splits = wave_splits if wave_splits >= 3 and not remainder else groups // 8
    if tiles * splits < cores or (splits - 1) * (-(-groups // splits)) >= groups:
        return None
    return tile, splits


def ascend_split_k_vocab_geometry(width: int, k: int, tile: int, cores: int) -> tuple[int, int, int]:
    """Return the full output tiles, tail tiles and K slices per tail tile."""
    tiles = width // tile
    tail = tiles % cores
    groups = k // 32
    if not tail:
        return tiles, 0, 1
    # Fit the tail in one wave where possible and keep each slice substantial.
    limit = min(groups, 8, max(1, cores // tail))
    splits = 1 << (limit.bit_length() - 1)
    return tiles - tail, tail, splits


def ascend_gdn_v_split_geometry(heads: int, value_dim: int, cores: int) -> tuple[int, int, int, int] | None:
    """Return the split count, base split rows, extra lines, and padded state tile."""
    from math import lcm

    if not 1 < heads < cores:
        return None
    splits = lcm(cores, heads) // heads
    if not 1 < splits <= 4:
        return None
    # AIVs write directly into one FP32 head vector. Split only at 32-byte
    # boundaries so concurrent stores own separate lines.
    rows_per_line = ASCEND_GDN_CORE_ROWS_PER_LINE
    lines = -(-value_dim // rows_per_line)
    if lines < splits:
        return None
    base_lines, extra_lines = divmod(lines, splits)
    max_rows = (base_lines + bool(extra_lines)) * rows_per_line
    return splits, base_lines * rows_per_line, extra_lines, 1 << (max_rows - 1).bit_length()


def ascend_npu_options(options: Mapping[str, object]) -> dict[str, object]:
    """Validate the target-owned Cube/Vector compile switches stored in a launch."""
    if not isinstance(options, Mapping):
        raise CodegenError("Ascend NPU options must be a mapping.")
    for name, value in options.items():
        if name == "set_workspace_multibuffer":
            valid = type(value) is int and value in (2, 4)
        elif name in {"enable_hivm_auto_cv_balance", "unit_flag"}:
            valid = value is None or type(value) is bool
        else:
            valid = False
        if not valid:
            raise CodegenError(f"Invalid Ascend NPU option {name!r} with value {value!r}.")
    return dict(options)


def ascend_planar_q4_parameters(width: int, k: int, vector_cores: int) -> dict[str, object]:
    """Select N-contiguous tiles for wide projections and K-contiguous matrix tiles for tails."""
    wide_min_tasks = (2 * vector_cores + 2) // 3
    tile_n = next(
        (tile for tile in (256, 128, 64, 32)
         if width % tile == 0 and width // tile >= (wide_min_tasks if tile >= 128 else vector_cores)),
        None,
    )
    if tile_n is not None and k % 256 == 0:
        tile_k = min(256, 16384 // tile_n)
        return {
            "planar_q4_0": True,
            "planar_q4_layout": "tiled_k_major",
            "planar_q4_tile_n": tile_n,
            "planar_q4_tile_k": tile_k,
            "planar_q4_expand_scales": tile_n < 128,
        }
    tile_k = min(k & -k, 512)
    parameters = {
        "planar_q4_0": True,
        "planar_q4_layout": "matrix",
        "planar_q4_tile_k": tile_k,
    }
    if k >= 2048 and k % 1024 == 0:
        if width <= vector_cores and width % 2 == 0:
            parameters.update(planar_q4_tile_n=2, planar_q4_tile_k=min(k & -k, 2048), planar_q4_loop_stages=2)
        elif width < 8 * vector_cores and width >= 4 * vector_cores and k >= 4096:
            parameters.update(planar_q4_tile_n=8, planar_q4_tile_k=1024, planar_q4_loop_stages=1)
        elif width % 16 == 0 and width // 16 >= wide_min_tasks:
            parameters.update(planar_q4_tile_n=16, planar_q4_loop_stages=1)
    return parameters
