# SPDX-License-Identifier: Apache-2.0
"""CPU interpreter checks; TRITON_INTERPRET=1, no NPU or model workload."""

import os

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import attention_ops as attention_ops
from vllm_ascend.models.hy_v4_flash import cache as cache_ops
from vllm_ascend.models.hy_v4_flash.attention_metadata import PackedC8KV
from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires CPU Triton interpreter")


@pytest.mark.parametrize("candidates", [1, 7, 128, 2048, 2054])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_compact_integer_indices_matches_stable_partition(candidates, dtype):
    rng = torch.Generator().manual_seed(1024)
    values = torch.randint(-2, 97, (7, candidates), generator=rng, dtype=dtype)
    values[0].fill_(-1)
    values[1].fill_(17)
    values[2, ::2] = -1
    values[3, candidates // 2 :] = -1
    values[4, : candidates // 2] = -1
    # Exercise a non-contiguous row stride, plus repeated values and holes.
    storage = torch.full((7, candidates + 3), -33, dtype=dtype)
    storage[:, :candidates].copy_(values)
    actual = torch.empty_like(values)
    mask = torch.empty_like(values, dtype=torch.bool)
    cache_ops._compact_c8_positions_and_mask[(values.size(0),)](
        storage, actual, mask, candidates, storage.stride(0), 1 << (candidates - 1).bit_length()
    )
    expected = torch.full_like(values, -1)
    for i, row in enumerate(values):
        valid = row[row >= 0]
        expected[i, : valid.numel()] = valid
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(mask, expected < 0)


@pytest.mark.parametrize("batch,padded", [(1, 3), (3, 3), (9, 16), (33, 64)])
@pytest.mark.parametrize("window,topk", [(0, 4), (7, 19), (128, 1024)])
def test_fused_c8_metadata_overwrites_padding_and_matches_reference(batch, padded, window, topk):
    width, columns = 6, 17
    rng = torch.Generator().manual_seed(1024)
    snapshot = torch.randint(-2, 260, (batch * 3, topk * 2), generator=rng)[:, ::2]
    current = torch.arange(batch * columns * 2).reshape(batch, columns * 2)[:, ::2]
    active = torch.arange(padded) < batch
    active[::3] = False
    sources = torch.arange(padded).clamp_max(batch - 1) * 3
    anchors = torch.arange(padded) + 5
    shape = (padded, width, topk + window + width)
    actual = torch.full(shape, -77, dtype=torch.int64)
    table = torch.full((padded, columns), -77, dtype=torch.int32)
    dfly_speculator._prepare_c8_metadata_kernel[(padded, width)](
        actual,
        table,
        snapshot,
        current,
        active,
        sources,
        anchors,
        batch,
        width,
        topk,
        window,
        snapshot.stride(0),
        snapshot.stride(1),
        current.stride(0),
        current.stride(1),
        table.stride(0),
        columns,
        shape[-1],
        dfly_speculator.PREPARE_BLOCK,
    )
    expected = dfly_speculator.build_reuse_indices(snapshot[sources], anchors, width, window, active)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(table[:batch], current.to(torch.int32), rtol=0, atol=0)
    assert table[batch:].eq(0).all()


@pytest.mark.parametrize("prepacked", [False, True])
def test_native_context_respects_packed_reader_mask(prepacked):
    selected = torch.tensor([[1, -1, 2], [-1, -1, -1]])
    torch.manual_seed(1024)
    kv = torch.randn(2, 3, 576, dtype=torch.float32)
    query = torch.randn(2, 2, 576, dtype=torch.bfloat16)
    sink = torch.zeros(2)
    nope, rope = kv[..., :512].unsqueeze(2), kv[..., 512:].unsqueeze(2)
    if prepacked:
        nope, rope = cache_ops.compact_kv_rows(selected, nope, rope)
        mask = torch.tensor([[False, False, True], [True, True, True]])[:, None, None]
        rows = PackedC8KV(torch.cat((nope, rope), -1).squeeze(2), mask)
    else:
        rows = (nope, rope, selected.lt(0)[:, None, None])
    actual = attention_ops.native_mla_context(
        query,
        selected,
        rows,
        sink,
        0.04,
    )
    expected = attention_ops.native_mla_context(
        query,
        selected,
        kv,
        sink,
        0.04,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
