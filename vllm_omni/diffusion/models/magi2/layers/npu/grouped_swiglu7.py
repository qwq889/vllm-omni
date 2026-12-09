# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend BF16 grouped Gate/Up projection with a SwiGLU7 epilogue."""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import tl, triton

from .swiglu7 import _swiglu7_fp32, is_contiguous_nd, triton_ascend_ready


@triton.jit
def _grouped_gate_up_swiglu7_kernel(
    x_ptr,
    gate_weight_ptr,
    up_weight_ptr,
    group_offsets_ptr,
    tile_offsets_ptr,
    out_ptr,
    GROUPS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    cols_per_row_tile: tl.constexpr = tl.cdiv(N, BLOCK_N)
    row_tile = pid // cols_per_row_tile
    if row_tile < tl.load(tile_offsets_ptr + GROUPS):
        # The extra leading zero makes both offset reads valid for expert 0.
        low = tl.full((), 0, tl.int32)
        high = tl.full((), GROUPS - 1, tl.int32)
        for _ in range(SEARCH_STEPS):
            mid = (low + high) // 2
            before_end = row_tile < tl.load(tile_offsets_ptr + mid + 1)
            low = tl.where(before_end, low, mid + 1)
            high = tl.where(before_end, mid, high)
        expert = low
        first_tile = tl.load(tile_offsets_ptr + expert)
        first_row = tl.load(group_offsets_ptr + expert)
        end_row = tl.load(group_offsets_ptr + expert + 1)
        rows = first_row + (row_tile - first_tile) * BLOCK_M + tl.arange(0, BLOCK_M)
        columns = (pid % cols_per_row_tile) * BLOCK_N + tl.arange(0, BLOCK_N)
        weight_offset = expert * (K * N)
        gate_acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        up_acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for k_tile in range(tl.cdiv(K, BLOCK_K)):
            channels = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + rows[:, None] * K + channels[None, :],
                mask=(rows[:, None] < end_row) & (channels[None, :] < K),
                other=0,
            )
            weight_indices = weight_offset + channels[:, None] * N + columns[None, :]
            weight_mask = (channels[:, None] < K) & (columns[None, :] < N)
            gate_weight = tl.load(gate_weight_ptr + weight_indices, mask=weight_mask, other=0)
            up_weight = tl.load(up_weight_ptr + weight_indices, mask=weight_mask, other=0)
            gate_acc = tl.dot(x, gate_weight, gate_acc)
            up_acc = tl.dot(x, up_weight, up_acc)

        # Match the existing materialized BF16 GEMM boundary before
        # evaluating the activation in FP32. Only the activation is stored.
        result = _swiglu7_fp32(gate_acc.to(tl.bfloat16), up_acc.to(tl.bfloat16))
        tl.store(
            out_ptr + rows[:, None] * N + columns[None, :],
            result.to(tl.bfloat16),
            mask=(rows[:, None] < end_row) & (columns[None, :] < N),
        )


def try_grouped_gate_up_swiglu7(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    group_ends: torch.Tensor,
) -> torch.Tensor | None:
    """Use the fused kernel for eager BF16 inference with cumulative group ends."""
    if (
        os.environ.get("MAGI2_FUSED_GATE_UP_GMM", "0").lower() not in ("1", "true")
        or x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or w_gate.ndim != 3
        or w_gate.shape != w_up.shape
        or x.shape[1] != w_gate.shape[1]
        or group_ends.shape != (w_gate.shape[0],)
        or group_ends.dtype != torch.int64
        or not x.numel()
        or not w_gate.numel()
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and (x.requires_grad or w_gate.requires_grad or w_up.requires_grad))
        or not triton_ascend_ready()
        or not all(t.device == x.device and t.dtype == x.dtype and is_contiguous_nd(t) for t in (x, w_gate, w_up))
        or group_ends.device != x.device
        or not is_contiguous_nd(group_ends)
    ):
        return None

    groups, k, n = w_gate.shape
    if max(x.numel(), x.shape[0] * n, w_gate.numel()) > 2**31 - 1:
        return None
    # The release has a 256-wide reduction. Keeping all of it in one
    # Cube tile avoids the overhead of multiple accumulation rounds.
    block_m, block_n, block_k = (64, 128, 256) if k == 256 and n % 128 == 0 else (64, 64, 64)
    group_offsets = torch.nn.functional.pad(group_ends.to(torch.int32), (1, 0))
    counts = torch.diff(group_offsets)
    tile_offsets = torch.nn.functional.pad(
        torch.cumsum((counts + block_m - 1) // block_m, dim=0, dtype=torch.int32), (1, 0)
    )
    output = x.new_empty((x.shape[0], n))
    programs = (triton.cdiv(x.shape[0], block_m) + groups - 1) * triton.cdiv(n, block_n)
    _grouped_gate_up_swiglu7_kernel[(programs, 1, 1)](
        x,
        w_gate,
        w_up,
        group_offsets,
        tile_offsets,
        output,
        GROUPS=groups,
        SEARCH_STEPS=(groups - 1).bit_length(),
        K=k,
        N=n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        enable_fp_fusion=False,
        multibuffer=False,
    )
    return output
