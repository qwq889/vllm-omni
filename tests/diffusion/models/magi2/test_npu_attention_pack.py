# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 attention preparation against the eager Ulysses send layout."""

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize(
    ("tokens", "heads", "kv_heads", "world_size", "rotary_dim", "num_modalities"),
    [(67, 8, 4, 2, 96, 3), (33, 4, 4, 4, 128, 1)],
)
@torch.inference_mode()
def test_npu_qk_norm_rope_pack(tokens, heads, kv_heads, world_size, rotary_dim, num_modalities, monkeypatch):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires NPU")

    from vllm_omni.diffusion.models.magi2 import modeling_magi2
    from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
    from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2PreviewConfig
    from vllm_omni.diffusion.models.magi2.layers.native.normalization import MultiModalityRMSNorm
    from vllm_omni.diffusion.models.magi2.layers.native.rope import apply_rotary_emb
    from vllm_omni.diffusion.models.magi2.layers.npu.swiglu7 import triton_ascend_ready
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup, scatter_heads_gather_seqlen

    if not triton_ascend_ready():
        pytest.skip("requires Triton-Ascend")

    dim = 128
    device = torch.device("npu")
    generator = torch.Generator().manual_seed(341)
    config = Magi2PreviewConfig(hidden_size=heads * dim, num_query_groups=kv_heads, head_dim=dim)
    attention = modeling_magi2.Magi2Attention(config, num_modality=num_modalities).to(device)
    qkv = torch.randn(tokens, (heads + 2 * kv_heads) * dim, generator=generator).to(device, torch.bfloat16)
    qkv = torch_npu.npu_format_cast(qkv, 2)
    rope = torch.randn(tokens, rotary_dim, generator=generator).to(device)
    mapping = (torch.arange(tokens, dtype=torch.int64, device=device) % num_modalities).contiguous()
    dispatcher = ModalityDispatcher(mapping, num_modalities)
    cpu_dispatcher = ModalityDispatcher(mapping.cpu(), num_modalities)

    def reference_norm(norm):
        reference = MultiModalityRMSNorm(
            dim, eps=norm.eps, num_modality=num_modalities, out_dtype=torch.float32
        )
        values = torch.randn(norm.weight.shape, generator=generator) * 0.2
        norm.weight.copy_(values.to(device))
        reference.weight.copy_(values)
        return lambda x, _dispatcher: reference(x.cpu(), cpu_dispatcher).to(device)

    attention.k_norm.eps = 1e-4
    for norm in (attention.q_norm, attention.k_norm):
        monkeypatch.setattr(norm, "forward", reference_norm(norm))

    def fake_qkv(_x, _dispatcher):
        return qkv

    def fake_gate(_x, _dispatcher):
        return qkv[:, :heads]

    monkeypatch.setattr(attention.pre_norm, "forward", lambda x, _dispatcher: x)
    monkeypatch.setattr(attention.linear_qkv, "forward", fake_qkv)
    monkeypatch.setattr(attention.linear_g, "forward", fake_gate)
    def reference_rope(x, cos, sin):
        return apply_rotary_emb(x.cpu(), cos.cpu(), sin.cpu()).to(device)

    monkeypatch.setattr(modeling_magi2, "apply_rotary_emb", reference_rope)
    group = Magi2ParallelGroup(group=None, rank=0, world_size=world_size)
    monkeypatch.setattr(modeling_magi2, "get_magi2_ulysses_group", lambda: group)

    # Compare to the actual eager packing helper while skipping the collective itself.
    def fake_exchange(send, _head_counts, _split_sizes, _group):
        return send

    monkeypatch.setattr("vllm_omni.diffusion.models.magi2.parallel.exchange_ulysses_heads", fake_exchange)
    monkeypatch.setenv("MAGI2_FUSED_QK_NORM_ROPE_PACK", "0")
    unpacked, _ = attention.project(qkv, rope, dispatcher)
    assert isinstance(unpacked, tuple)
    expected = scatter_heads_gather_seqlen((tensor.cpu() for tensor in unpacked), [tokens] * world_size, group)
    monkeypatch.setenv("MAGI2_FUSED_QK_NORM_ROPE_PACK", "1")
    actual, _ = attention.project(qkv, rope, dispatcher)
    assert isinstance(actual, torch.Tensor)
    q_expected, k_expected, v_expected = expected.split(
        (heads // world_size, kv_heads // world_size, kv_heads // world_size), dim=1
    )
    q, k, v = actual.split((heads // world_size, kv_heads // world_size, kv_heads // world_size), dim=1)
    torch.testing.assert_close(q.cpu(), q_expected.cpu(), atol=0.016, rtol=0.003)
    torch.testing.assert_close(k.cpu(), k_expected.cpu(), atol=0.016, rtol=0.003)
    torch.testing.assert_close(v.cpu(), v_expected.cpu(), atol=0, rtol=0)

    # Unsupported layouts must return the standard Q/K/V tuple.
    noncontiguous_rope = rope.T.contiguous().T
    fallback, _ = attention.project(qkv, noncontiguous_rope, dispatcher)
    assert isinstance(fallback, tuple)
