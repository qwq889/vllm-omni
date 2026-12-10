# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 attention preparation that writes directly to the Ulysses send buffer."""

import torch
from vllm.triton_utils import tl, triton

from ...common_layers import ModalityDispatcher
from .normalization import MultiModalityRMSNorm
from .swiglu7 import is_contiguous_nd, triton_ascend_ready


@triton.jit
def _load_norm_weight(q_weight_ptr, k_weight_ptr, offsets, mask, is_q):
    q = tl.load(q_weight_ptr + offsets, mask=mask & is_q, other=0)
    k = tl.load(k_weight_ptr + offsets, mask=mask & ~is_q, other=0)
    return tl.where(is_q, q, k) + 1.0


@triton.jit(do_not_specialize=["tokens"])
def _qk_norm_rope_pack_kernel(
    qkv_ptr,
    rope_ptr,
    inverse_ptr,
    modality_ptr,
    q_weight_ptr,
    k_weight_ptr,
    out_ptr,
    tokens,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WORLD: tl.constexpr,
    ROTARY_HALF: tl.constexpr,
    BLOCK_ROTARY: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    MULTIMODAL: tl.constexpr,
    Q_EPS: tl.constexpr,
    K_EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    total_heads: tl.constexpr = Q_HEADS + 2 * KV_HEADS
    q_local: tl.constexpr = Q_HEADS // WORLD
    kv_local: tl.constexpr = KV_HEADS // WORLD
    local_heads: tl.constexpr = q_local + 2 * kv_local

    head = tl.program_id(1)
    is_q = head < Q_HEADS
    is_k = (head >= Q_HEADS) & (head < Q_HEADS + KV_HEADS)
    kv_head = tl.where(is_k, head - Q_HEADS, head - Q_HEADS - KV_HEADS)
    peer = tl.where(is_q, head // q_local, kv_head // kv_local)
    packed_head = tl.where(is_q, head % q_local, q_local + kv_head % kv_local + tl.where(is_k, 0, kv_local))

    stride = tl.num_programs(0) * BLOCK_ROWS
    for start in range(tl.program_id(0) * BLOCK_ROWS, tokens, stride):
        token = start + tl.arange(0, BLOCK_ROWS)
        valid = token < tokens
        sorted_token = tl.load(inverse_ptr + token, mask=valid, other=0).to(tl.int32)
        input_base = (sorted_token * total_heads + head) * HEAD_DIM
        # Match scatter_heads_gather_seqlen: [destination, token, Q | K | V, dim].
        output_base = ((peer * tokens + token) * local_heads + packed_head) * HEAD_DIM

        if head < Q_HEADS + KV_HEADS:
            frequency = tl.arange(0, BLOCK_ROTARY)
            mask = valid[:, None] & (frequency[None, :] < ROTARY_HALF)
            first_in = qkv_ptr + input_base[:, None] + frequency[None, :]
            first = tl.load(first_in, mask=mask, other=0).to(tl.float32)
            second = tl.load(first_in + ROTARY_HALF, mask=mask, other=0).to(tl.float32)
            square_sum = tl.sum(first * first, axis=1) + tl.sum(second * second, axis=1)
            if 2 * ROTARY_HALF < HEAD_DIM:
                tail_channels = 2 * ROTARY_HALF + tl.arange(0, BLOCK_TAIL)
                tail_mask = valid[:, None] & (tail_channels[None, :] < HEAD_DIM)
                tail = tl.load(
                    qkv_ptr + input_base[:, None] + tail_channels[None, :], mask=tail_mask, other=0
                ).to(tl.float32)
                square_sum += tl.sum(tail * tail, axis=1)
            eps = tl.where(is_q, Q_EPS, K_EPS)
            inv_rms = tl.rsqrt(square_sum / HEAD_DIM + eps)

            if MULTIMODAL:
                modality = tl.load(modality_ptr + token, mask=valid, other=0).to(tl.int32)
                weight_base = modality * HEAD_DIM
            else:
                weight_base = tl.full((BLOCK_ROWS,), 0, tl.int32)
            first_weight = weight_base[:, None] + frequency[None, :]
            gamma_first = _load_norm_weight(q_weight_ptr, k_weight_ptr, first_weight, mask, is_q)
            gamma_second = _load_norm_weight(q_weight_ptr, k_weight_ptr, first_weight + ROTARY_HALF, mask, is_q)
            norm_first = first * inv_rms[:, None] * gamma_first
            norm_second = second * inv_rms[:, None] * gamma_second

            # The table uses original token order and stores sin before cos.
            angle = rope_ptr + token[:, None] * (2 * ROTARY_HALF) + frequency[None, :]
            sin = tl.load(angle, mask=mask, other=0).to(tl.float32)
            cos = tl.load(angle + ROTARY_HALF, mask=mask, other=0).to(tl.float32)
            output = out_ptr + output_base[:, None] + frequency[None, :]
            tl.store(output, norm_first * cos - norm_second * sin, mask=mask)
            tl.store(output + ROTARY_HALF, norm_second * cos + norm_first * sin, mask=mask)
            if 2 * ROTARY_HALF < HEAD_DIM:
                tail_weight = weight_base[:, None] + tail_channels[None, :]
                gamma_tail = _load_norm_weight(q_weight_ptr, k_weight_ptr, tail_weight, tail_mask, is_q)
                norm_tail = tail * inv_rms[:, None] * gamma_tail
                tl.store(out_ptr + output_base[:, None] + tail_channels[None, :], norm_tail, mask=tail_mask)
        else:
            channels = tl.arange(0, HEAD_DIM)
            value = tl.load(qkv_ptr + input_base[:, None] + channels[None, :], mask=valid[:, None], other=0)
            tl.store(out_ptr + output_base[:, None] + channels[None, :], value, mask=valid[:, None])


def try_qk_norm_rope_pack(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_norm: MultiModalityRMSNorm,
    k_norm: MultiModalityRMSNorm,
    modality_dispatcher: ModalityDispatcher,
    q_heads: int,
    kv_heads: int,
    world_size: int,
) -> torch.Tensor | None:
    """Prepare BF16 projections in rank-major send order, or defer to eager ops."""
    if (
        qkv.device.type != "npu"
        or qkv.dtype != torch.bfloat16
        or qkv.ndim != 2
        or torch.compiler.is_compiling()
        or world_size <= 1
        or q_heads <= 0
        or kv_heads <= 0
        or q_heads % world_size
        or kv_heads % world_size
        or not triton_ascend_ready()
    ):
        return None

    tokens, width = qkv.shape
    head_dim = q_norm.dim
    total_heads = q_heads + 2 * kv_heads
    inverse = modality_dispatcher.inv_permute_mapping
    modalities = modality_dispatcher.modality_mapping
    tensors = (qkv, rope, q_norm.weight, k_norm.weight, inverse, modalities)
    if (
        not tokens
        or qkv.numel() > 2**31 - 1
        or head_dim not in (32, 64, 128, 256)
        or width != total_heads * head_dim
        or k_norm.dim != head_dim
        or q_norm.num_patterns != 1
        or k_norm.num_patterns != 1
        or q_norm.num_modality != k_norm.num_modality
        or q_norm.num_modality not in (1, modality_dispatcher.num_modalities)
        or q_norm.out_dtype != torch.float32
        or k_norm.out_dtype != torch.float32
        or q_norm.weight.dtype != torch.float32
        or k_norm.weight.dtype != torch.float32
        or rope.ndim != 2
        or rope.shape[0] != tokens
        or not 0 < rope.shape[1] <= head_dim
        or rope.shape[1] % 32
        or rope.dtype not in (torch.float32, torch.bfloat16)
        or inverse.shape != (tokens,)
        or modalities.shape != (tokens,)
        or inverse.dtype not in (torch.int32, torch.int64)
        or modalities.dtype not in (torch.int32, torch.int64)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or not all(t.device == qkv.device and is_contiguous_nd(t) for t in tensors)
    ):
        return None

    output = qkv.new_empty((world_size * tokens, total_heads // world_size, head_dim))
    rotary_half = rope.shape[1] // 2
    block_rows = 8
    programs = min(max(1, 512 // total_heads), triton.cdiv(tokens, block_rows))
    _qk_norm_rope_pack_kernel[(programs, total_heads)](
        qkv,
        rope,
        inverse,
        modalities,
        q_norm.weight,
        k_norm.weight,
        output,
        tokens,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        WORLD=world_size,
        ROTARY_HALF=rotary_half,
        BLOCK_ROTARY=triton.next_power_of_2(rotary_half),
        BLOCK_TAIL=triton.next_power_of_2(max(1, head_dim - 2 * rotary_half)),
        MULTIMODAL=q_norm.num_modality > 1,
        Q_EPS=q_norm.eps,
        K_EPS=k_norm.eps,
        BLOCK_ROWS=block_rows,
        enable_fp_fusion=False,
    )
    return output
