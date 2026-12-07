# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 NPU mHC handlers using the Ascend fused kernels."""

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
)

from ...common_layers import MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler
from .swiglu7 import triton_ascend_ready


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


class MHCHandler(NativeMHCHandler):
    """Use the Ascend fused kernels when the mHC operands are eligible."""

    def compute_logits_fused(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        phi_scaled: torch.Tensor,
        eps: float,
        ones: torch.Tensor,
    ) -> tuple[MHCTensorTuple, torch.Tensor]:
        if x1.device.type != "npu":
            return super().compute_logits_fused(x1, x2, phi_scaled, eps, ones)
        self._check_fused_operands(x1, x2, phi_scaled)
        flat1 = x1.reshape(x1.shape[0], -1)
        flat2 = x2.reshape(x2.shape[0], -1)
        y1, _, _, x_sum = torch_npu.npu_add_rms_norm_cast(flat1, flat2, ones, eps)
        fused = y1.to(self.dtype) @ phi_scaled
        return self._split_logits(fused), x_sum.view(x1.shape)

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


__all__ = ["MHCHandler"]
