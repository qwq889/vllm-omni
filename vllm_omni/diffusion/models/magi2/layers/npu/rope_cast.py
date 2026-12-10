# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend half-split RoPE with direct BF16 output for MAGI-2 Q/K."""

import torch
from vllm.triton_utils import tl, triton

from .swiglu7 import is_contiguous_nd, triton_ascend_ready


@triton.jit
def _rope_cast_heads(
    x_ptr,
    rope_ptr,
    output_ptr,
    tokens,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_HALF: tl.constexpr,
    BLOCK_ROTARY: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    frequency = tl.arange(0, BLOCK_ROTARY)
    stride = tl.num_programs(0) * BLOCK_ROWS
    for start in range(tl.program_id(0) * BLOCK_ROWS, tokens * HEADS, stride):
        rows = start + tl.arange(0, BLOCK_ROWS)
        valid = rows < tokens * HEADS
        mask = valid[:, None] & (frequency[None, :] < ROTARY_HALF)
        offsets = rows[:, None] * HEAD_DIM + frequency[None, :]
        first = tl.load(x_ptr + offsets, mask=mask, other=0)
        second = tl.load(x_ptr + offsets + ROTARY_HALF, mask=mask, other=0)

        # The MAGI-2 table has one sin | cos row per token, shared across heads.
        angle = (rows // HEADS)[:, None] * (2 * ROTARY_HALF) + frequency[None, :]
        sin = tl.load(rope_ptr + angle, mask=mask, other=0).to(tl.float32)
        cos = tl.load(rope_ptr + angle + ROTARY_HALF, mask=mask, other=0).to(tl.float32)
        rotated_first = first * cos + (-second) * sin
        rotated_second = second * cos + first * sin
        tl.store(output_ptr + offsets, rotated_first.to(tl.bfloat16), mask=mask)
        tl.store(output_ptr + offsets + ROTARY_HALF, rotated_second.to(tl.bfloat16), mask=mask)

        if 2 * ROTARY_HALF < HEAD_DIM:
            channels = 2 * ROTARY_HALF + tl.arange(0, BLOCK_TAIL)
            tail_mask = valid[:, None] & (channels[None, :] < HEAD_DIM)
            tail_offsets = rows[:, None] * HEAD_DIM + channels[None, :]
            tail = tl.load(x_ptr + tail_offsets, mask=tail_mask, other=0)
            tl.store(output_ptr + tail_offsets, tail.to(tl.bfloat16), mask=tail_mask)


@triton.jit(do_not_specialize=["tokens"])
def _qk_rope_cast_kernel(
    q_ptr,
    k_ptr,
    rope_ptr,
    q_output_ptr,
    k_output_ptr,
    tokens,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_HALF: tl.constexpr,
    BLOCK_ROTARY: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _rope_cast_heads(
            q_ptr, rope_ptr, q_output_ptr, tokens, Q_HEADS, HEAD_DIM,
            ROTARY_HALF, BLOCK_ROTARY, BLOCK_TAIL, BLOCK_ROWS,
        )
    else:
        _rope_cast_heads(
            k_ptr, rope_ptr, k_output_ptr, tokens, K_HEADS, HEAD_DIM,
            ROTARY_HALF, BLOCK_ROTARY, BLOCK_TAIL, BLOCK_ROWS,
        )


def try_qk_rope_cast(
    q: torch.Tensor, k: torch.Tensor, rope: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Rotate contiguous FP32 Q/K in token order and write BF16 attention inputs."""
    if q.ndim != 3 or k.ndim != 3 or rope.ndim != 2:
        return None

    tokens, q_heads, head_dim = q.shape
    _, k_heads, _ = k.shape
    rotary_dim = rope.shape[1]
    if (
        q.device.type != "npu"
        or torch.compiler.is_compiling()
        or q.dtype != torch.float32
        or k.dtype != q.dtype
        or rope.dtype not in (torch.float32, torch.bfloat16)
        or k.shape[0] != tokens
        or k.shape[-1] != head_dim
        or rope.shape[0] != tokens
        or not (q.numel() and k.numel())
        or max(q.numel(), k.numel()) > 2**31 - 1
        or head_dim not in (32, 64, 128, 256)
        or not 0 < rotary_dim <= head_dim
        or rotary_dim % 32
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, rope)))
        or not triton_ascend_ready()
        or not all(t.device == q.device and is_contiguous_nd(t) for t in (q, k, rope))
    ):
        return None

    q_output = q.new_empty(q.shape, dtype=torch.bfloat16)
    k_output = k.new_empty(k.shape, dtype=torch.bfloat16)
    block_rows = 32
    programs = min(256, triton.cdiv(tokens * max(q_heads, k_heads), block_rows))
    _qk_rope_cast_kernel[(programs, 2)](
        q,
        k,
        rope,
        q_output,
        k_output,
        tokens,
        Q_HEADS=q_heads,
        K_HEADS=k_heads,
        HEAD_DIM=head_dim,
        ROTARY_HALF=rotary_dim // 2,
        BLOCK_ROTARY=triton.next_power_of_2(rotary_dim // 2),
        BLOCK_TAIL=triton.next_power_of_2(max(1, head_dim - rotary_dim)),
        BLOCK_ROWS=block_rows,
        enable_fp_fusion=False,
    )
    return q_output, k_output
