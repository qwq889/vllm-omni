# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fused four-stream MAGI-2 mHC post-processing for Ascend."""

from __future__ import annotations

import os

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_omni.diffusion.layers.mhc import (
    _FAILED_MHC_KERNELS,
    _cache_mhc_kernel_failure,
    _is_mhc_oom_error,
    _mhc_kernel_key,
    _mhc_mix_tile,
)

from ...common_layers import MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler
from .swiglu7 import is_contiguous_nd, triton_ascend_ready


@triton.jit
def _mhc_post_residual_npu_kernel(
    post_ptr,
    residual_ptr,
    alpha_post_ptr,
    bias_post_ptr,
    alpha_residual_ptr,
    bias_residual_ptr,
    post_out_ptr,
    residual_out_ptr,
    tokens,
    post_stride,
    residual_stride,
    scale,
    epsilon,
    ITERATIONS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = token < tokens
    stream = tl.arange(0, 4)
    matrix_offset = stream[:, None] * 4 + stream[None, :]

    post = tl.load(post_ptr + token[:, None] * post_stride + stream[None, :], mask=valid[:, None], other=0)
    alpha_post = tl.load(alpha_post_ptr)
    bias_post = tl.load(bias_post_ptr + stream)
    post = 2.0 * tl.sigmoid(alpha_post * scale * post + bias_post[None, :])

    matrix = tl.load(
        residual_ptr + token[:, None, None] * residual_stride + matrix_offset[None, :, :],
        mask=valid[:, None, None],
        other=0,
    )
    alpha_residual = tl.load(alpha_residual_ptr)
    bias_residual = tl.load(bias_residual_ptr + matrix_offset)
    matrix = alpha_residual * scale * matrix + bias_residual[None, :, :]

    # Match the native global amax, including propagation of any NaN for a token.
    nan_count = tl.sum(tl.sum((matrix != matrix).to(tl.int32), axis=2), axis=1)
    maximum = tl.max(tl.max(matrix, axis=2), axis=1)
    maximum = tl.where(nan_count > 0, float("nan"), maximum)
    matrix = tl.exp(matrix - maximum[:, None, None])
    for _ in range(ITERATIONS):
        matrix = matrix / (tl.sum(matrix, axis=1)[:, None, :] + epsilon)
        matrix = matrix / (tl.sum(matrix, axis=2)[:, :, None] + epsilon)

    tl.store(
        post_out_ptr + token[:, None] * 4 + stream[None, :],
        post.to(post_out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )
    tl.store(
        residual_out_ptr + token[:, None, None] * 16 + matrix_offset[None, :, :],
        matrix.to(residual_out_ptr.dtype.element_ty),
        mask=valid[:, None, None],
    )


def try_mhc_post_residual(
    post: MHCTensorTuple,
    residual: MHCTensorTuple,
    *,
    scale: float,
    iterations: int,
    epsilon: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    alpha_post, bias_post, post_logits = post
    alpha_residual, bias_residual, residual_logits = residual
    tensors = (post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual)
    device = post_logits.device

    # MAGI-2 splits a [T, 24] projection into views, so the token strides may be greater than 4 and 16.
    if (
        device.type != "npu"
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or post_logits.ndim != 2
        or post_logits.shape[1] != 4
        or post_logits.shape[0] == 0
        or post_logits.stride(1) != 1
        or residual_logits.shape != (post_logits.shape[0], 4, 4)
        or residual_logits.stride()[1:] != (4, 1)
        or alpha_post.numel() != 1
        or alpha_residual.numel() != 1
        or bias_post.shape != (4,)
        or bias_residual.shape != (4, 4)
        or not bias_post.is_contiguous()
        or not bias_residual.is_contiguous()
        or not isinstance(iterations, int)
        or not 0 <= iterations <= 64
        or out_dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or any(t.dtype != torch.float32 or t.device != device for t in tensors)
        or not triton_ascend_ready()
        or any(torch_npu.get_npu_format(t) != 2 for t in tensors)
    ):
        return None

    failure_key = _mhc_kernel_key(post_logits, "magi2_ascend_post_residual")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    tokens = post_logits.shape[0]
    post_out = post_logits.new_empty((tokens, 4), dtype=out_dtype)
    residual_out = residual_logits.new_empty((tokens, 4, 4), dtype=out_dtype)
    block_tokens = 32
    try:
        _mhc_post_residual_npu_kernel[(triton.cdiv(tokens, block_tokens), 1, 1)](
            *tensors,
            post_out,
            residual_out,
            tokens,
            post_logits.stride(0),
            residual_logits.stride(0),
            scale,
            epsilon,
            ITERATIONS=iterations,
            BLOCK_T=block_tokens,
            enable_fp_fusion=False,
        )
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None
    return post_out, residual_out


@triton.jit
def _mhc_mix_npu_kernel(
    streams_ptr,
    branch_ptr,
    post_ptr,
    matrix_ptr,
    out_ptr,
    total_tiles,
    HIDDEN: tl.constexpr,
    TILES_PER_TOKEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    first_tile = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    for tile in range(first_tile, total_tiles, step):
        token = tile // TILES_PER_TOKEN
        channels = (tile % TILES_PER_TOKEN) * BLOCK_C + tl.arange(0, BLOCK_C)
        _mhc_mix_tile(streams_ptr, branch_ptr, post_ptr, matrix_ptr, out_ptr, HIDDEN, token, channels, BLOCK_C)


def try_mhc_mix(
    streams: torch.Tensor,
    branch_output: torch.Tensor,
    post_coefficients: torch.Tensor,
    residual_matrix: torch.Tensor,
) -> torch.Tensor | None:
    tensors = (streams, branch_output, post_coefficients, residual_matrix)
    device = streams.device
    if (
        device.type != "npu"
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled(device.type)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or streams.ndim != 3
        or streams.shape[1] != 4
        or streams.numel() == 0
        or branch_output.shape != (streams.shape[0], streams.shape[2])
        or post_coefficients.shape != streams.shape[:2]
        or residual_matrix.shape != (streams.shape[0], 4, 4)
        or streams.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or any(t.device != device or t.dtype != streams.dtype for t in tensors)
        or not triton_ascend_ready()
        or not all(is_contiguous_nd(t) for t in tensors)
    ):
        return None

    failure_key = _mhc_kernel_key(streams, "magi2_ascend_mix")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    tokens, _, hidden = streams.shape
    output = torch.empty_like(streams)
    block_channels = 512
    tiles_per_token = triton.cdiv(hidden, block_channels)
    total_tiles = tokens * tiles_per_token
    # Limit the launch grid independently of the number of video tokens.
    programs = min(total_tiles, 512)
    try:
        _mhc_mix_npu_kernel[(programs, 1, 1)](
            *tensors,
            output,
            total_tiles,
            HIDDEN=hidden,
            TILES_PER_TOKEN=tiles_per_token,
            BLOCK_C=block_channels,
            enable_fp_fusion=False,
        )
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None
    return output


def try_mhc_post_op(
    streams: torch.Tensor,
    branch_output: torch.Tensor,
    post_coefficients: torch.Tensor,
    residual_matrix: torch.Tensor,
) -> torch.Tensor | None:
    tensors = (streams, branch_output, post_coefficients, residual_matrix)
    device = streams.device
    if (
        device.type != "npu"
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled(device.type)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or streams.ndim != 3
        or streams.shape[1] != 4
        or streams.numel() == 0
        or branch_output.shape != (streams.shape[0], streams.shape[2])
        or post_coefficients.shape != streams.shape[:2]
        or residual_matrix.shape != (streams.shape[0], 4, 4)
        or streams.dtype not in (torch.bfloat16, torch.float16)
        or any(t.dtype != streams.dtype for t in tensors)
        or not all(is_contiguous_nd(t) for t in tensors)
    ):
        return None

    failure_key = _mhc_kernel_key(streams, "magi2_npu_op_mhc_post")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    # npu_mhc_post consumes fp32 hRes/hPost; upcast the out_dtype-rounded coefficients exactly.
    # The op contracts h_res[input, output] with streams, so transpose MAGI-2's [output, input] layout.
    h_res = residual_matrix.float().transpose(-2, -1).contiguous()
    h_post = post_coefficients.float()
    try:
        return torch_npu.npu_mhc_post(streams, h_res, branch_output, h_post)
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None


class MHCHandler(NativeMHCHandler):
    """Dispatch MAGI-2 PostResidual and Mix to opt-in Ascend kernels or torch_npu mHC ops."""

    def compute_post_residual(
        self,
        post: MHCTensorTuple,
        residual: MHCTensorTuple,
        *,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not torch.compiler.is_compiling()
            and os.environ.get("MAGI2_FUSED_MHC_POST_RESIDUAL", "0").lower() in ("1", "true")
        ):
            output = try_mhc_post_residual(
                post,
                residual,
                scale=self.matmul_scale,
                iterations=self.sinkhorn_iterations,
                epsilon=self.sinkhorn_epsilon,
                out_dtype=out_dtype,
            )
            if output is not None:
                return output
        return super().compute_post_residual(post, residual, out_dtype=out_dtype)


    def hyper_connect(
        self,
        residual_streams: torch.Tensor,
        branch_output: torch.Tensor,
        post_coefficients: torch.Tensor,
        residual_matrix: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.compiler.is_compiling() and os.environ.get("MAGI2_NPU_MHC_POST", "0").lower() in ("1", "true"):
            self._check_multi(residual_streams)
            output = try_mhc_post_op(residual_streams, branch_output, post_coefficients, residual_matrix)
            if output is not None:
                return output
        if not torch.compiler.is_compiling() and os.environ.get("MAGI2_FUSED_MHC_MIX", "0").lower() in ("1", "true"):
            self._check_multi(residual_streams)
            output = try_mhc_mix(residual_streams, branch_output, post_coefficients, residual_matrix)
            if output is not None:
                return output
        return super().hyper_connect(residual_streams, branch_output, post_coefficients, residual_matrix)


__all__ = ["MHCHandler"]
