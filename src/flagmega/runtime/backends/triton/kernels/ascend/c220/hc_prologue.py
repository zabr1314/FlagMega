# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Ascend vector tiles for the grouped-stream Q4_0 prologue."""

import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.ascend.c220.extensions import extension as al
from flagmega.runtime.backends.triton.kernels.ascend.c220.small_block_proj import (
    planar_q4_k_major,
    planar_q4_matrix,
    planar_q4_source,
)


@triton.jit
def _q4_coefficients(lo, hi, F16_CODES: tl.constexpr):
    if F16_CODES:
        # The complete code and its high digit both include an FP16 bias of 256.
        delta = hi * 0.0625 - lo
        correction = -8.0 * tl.sum(lo + hi, 1) - 256.0 * tl.sum(lo + delta, 1)
        return delta, correction
    return hi, tl.full((lo.shape[0],), 0, tl.float32)


@triton.jit
def _tiled_q4_groups(weight, tile, group, lo, hi, correction, N: tl.constexpr,
                     K: tl.constexpr, BN: tl.constexpr, GROUPS: tl.constexpr,
                     F16_CODES: tl.constexpr):
    cols = tl.arange(0, BN)
    lanes = tl.arange(0, GROUPS * 16)
    blocks = tl.arange(0, GROUPS)
    tile_group = tile * (K // 32) + group
    if F16_CODES:
        codes_base = weight.to(tl.pointer_type(tl.float16))
        scales_base = codes_base + N * (K // 2)
    else:
        codes_base = weight
        scales_base = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
    codes = tl.load(codes_base + (tile_group * 16 + lanes[:, None]) * BN + cols[None, :])
    scale = tl.load(scales_base + (tile_group + blocks[:, None]) * BN + cols[None, :]).to(tl.float32)
    codes = codes.reshape((GROUPS, 16, BN))
    if F16_CODES:
        high = (codes.to(tl.uint16, bitcast=True) & 0xffc0).to(tl.float16, bitcast=True)
        products = tl.fma(codes.to(tl.float32), lo[:, :, None], high.to(tl.float32) * hi[:, :, None])
        dots = tl.sum(products, 1) + correction[:, None]
    else:
        codes = codes.to(tl.int16)
        low = ((codes & 15) - 8).to(tl.float32)
        high = ((codes >> 4) - 8).to(tl.float32)
        dots = tl.sum(tl.fma(low, lo[:, :, None], high * hi[:, :, None]), 1)
    return dots, scale


@triton.jit
def _store_collapse(norm, result, projected, start, COUNT: tl.constexpr,
                    WIDTH: tl.constexpr, BN: tl.constexpr, STREAM_SCALE: tl.constexpr):
    stream = tl.arange(0, COUNT)
    col = tl.arange(0, BN)
    value = tl.load(norm + stream[:, None] * WIDTH + start + col[None, :])
    weighted = value * (1.0 / (1.0 + tl.exp(-tl.reshape(projected, (COUNT, BN)))))
    tl.store(result + start + col, tl.sum(weighted, 0) * STREAM_SCALE)


@triton.jit
def up_collapse(norm, head, weight, result, pid, COUNT: tl.constexpr,
                WIDTH: tl.constexpr, RANK: tl.constexpr, BN: tl.constexpr,
                STREAM_SCALE: tl.constexpr, CORES: tl.constexpr = 48,
                LEGACY: tl.constexpr = True, F16_CODES: tl.constexpr = False):
    lo, hi = planar_q4_source(head, RANK)
    if LEGACY:
        half_width: tl.constexpr = WIDTH // 2
        wide_tasks: tl.constexpr = half_width // 64
        if pid < wide_tasks:
            projected = planar_q4_k_major(lo, hi, weight, pid * COUNT * 64, COUNT * half_width,
                                          RANK, COUNT * 64, 32, False)
            _store_collapse(norm, result, projected, pid * 64, COUNT, WIDTH, 64, STREAM_SCALE)
        else:
            tile = pid - wide_tasks
            half_weight_bytes: tl.constexpr = COUNT * half_width * (RANK // 32) * 18
            projected = planar_q4_k_major(lo, hi, weight + half_weight_bytes, tile * COUNT * 32,
                                          COUNT * half_width, RANK, COUNT * 32, 64, False)
            _store_collapse(norm, result, projected, half_width + tile * 32, COUNT, WIDTH, 32, STREAM_SCALE)
    else:
        hi, correction = _q4_coefficients(lo, hi, F16_CODES)
        for tile in tl.range(pid, WIDTH // BN, CORES):
            dots, scale = _tiled_q4_groups(weight, tile, 0, lo, hi, correction,
                                          COUNT * WIDTH, RANK, COUNT * BN, RANK // 32, F16_CODES)
            projected = tl.sum(dots * scale, 0)
            _store_collapse(norm, result, projected, tile * BN, COUNT, WIDTH, BN, STREAM_SCALE)


@triton.jit
def _down_tile(lo, hi, weight, tile, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
               F16_CODES: tl.constexpr):
    GROUPS: tl.constexpr = 64
    hi, correction = _q4_coefficients(lo, hi, F16_CODES)
    acc = tl.zeros((GROUPS, BN), tl.float32)
    for group in tl.range(0, K // 32, GROUPS, num_stages=1):
        xlo = al.extract_slice(lo, (group, 0), (GROUPS, 16), (1, 1))
        xhi = al.extract_slice(hi, (group, 0), (GROUPS, 16), (1, 1))
        bias = al.extract_slice(correction, (group,), (GROUPS,), (1,))
        dots, scale = _tiled_q4_groups(weight, tile, group, xlo, xhi, bias, N, K, BN, GROUPS, F16_CODES)
        acc = tl.fma(dots, scale, acc)
    return tl.sum(acc, 0)


@triton.jit
def norm_down_gate(streams, residual, affine, weight, updated, norm, head, gates, pid,
                   COUNT: tl.constexpr, WIDTH: tl.constexpr,
                   RANK: tl.constexpr, ROWS: tl.constexpr, EPS: tl.constexpr, BIAS: tl.constexpr,
                   SCALE: tl.constexpr, RESIDUAL: tl.constexpr,
                   LEGACY: tl.constexpr = True, F16_CODES: tl.constexpr = False,
                   CORES: tl.constexpr = 48):
    PACKED: tl.constexpr = COUNT * WIDTH
    NORM_PIECES: tl.constexpr = 2 if triton.cdiv(ROWS, 8) + COUNT * 2 <= CORES else 1
    NORM_START: tl.constexpr = CORES - COUNT * NORM_PIECES
    if (pid >= NORM_START) & (pid < CORES):
        task = pid - NORM_START
        stream = task if NORM_PIECES == 1 else task // NORM_PIECES
        cols = tl.arange(0, WIDTH)
        offsets = stream * WIDTH + cols
        value = tl.load(streams + offsets)
        if RESIDUAL:
            value += tl.load(residual + offsets)
        inverse = tl.rsqrt(tl.sum(value * value, 0) * (1.0 / WIDTH) + EPS)
        if NORM_PIECES == 2:
            piece = task % NORM_PIECES
            piece_start = piece * (WIDTH // 2)
            tile = al.extract_slice(value, (piece_start,), (WIDTH // 2,), (1,))
            out = stream * WIDTH + piece_start + tl.arange(0, WIDTH // 2)
            affine_part = tl.load(affine + out).to(tl.float32) + BIAS
            tl.store(norm + out, (tile * inverse) * affine_part)
            if RESIDUAL:
                tl.store(updated + out, tile)
        else:
            affine_part = tl.load(affine + offsets).to(tl.float32) + BIAS
            tl.store(norm + offsets, (value * inverse) * affine_part)
            if RESIDUAL:
                tl.store(updated + offsets, value)

    elif pid < triton.cdiv(ROWS, 8):
        stream = tl.arange(0, COUNT)
        cols = tl.arange(0, WIDTH)
        offsets = stream[:, None] * WIDTH + cols[None, :]
        value = tl.load(streams + offsets)
        if RESIDUAL:
            value += tl.load(residual + offsets)
        inverse = tl.rsqrt(tl.sum(value * value, 1) * (1.0 / WIDTH) + EPS)
        normalized = (value * inverse[:, None]) * (tl.load(affine + offsets).to(tl.float32) + BIAS)
        groups = tl.reshape(normalized, (PACKED // 32, 32))
        lo = al.extract_slice(groups, (0, 0), (PACKED // 32, 16), (1, 1))
        hi = al.extract_slice(groups, (0, 16), (PACKED // 32, 16), (1, 1))
        if ROWS == RANK or pid < RANK // 8:
            rows = pid * 8 + tl.arange(0, 8)
            if LEGACY:
                projected = planar_q4_matrix(lo, hi, weight, rows, tl.full((8,), True, tl.int1),
                                             ROWS, PACKED, 1024, False, 1)
            else:
                projected = _down_tile(lo, hi, weight, pid, RANK, PACKED, 8, F16_CODES)
            scaled = projected * SCALE
            tl.store(head + rows, scaled / (1.0 + tl.exp(-scaled)))
        else:
            gate_lane = tl.arange(0, COUNT)
            if LEGACY:
                gate_value = planar_q4_matrix(lo, hi, weight, RANK + gate_lane, tl.full((COUNT,), True, tl.int1),
                                              ROWS, PACKED, 1024, False, 1)
            else:
                row_bytes: tl.constexpr = PACKED // 32 * (34 if F16_CODES else 18)
                gate_value = _down_tile(lo, hi, weight + RANK * row_bytes, 0, COUNT, PACKED, COUNT, F16_CODES)
            tl.store(gates + gate_lane, 2.0 / (1.0 + tl.exp(-(gate_value * 0.25))))
