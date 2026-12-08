from types import SimpleNamespace

import pytest
import torch


def test_kv_capacity_round_trips_through_safe_worker_rpc(monkeypatch):
    pytest.importorskip("vllm")
    from vllm import envs  # noqa: PLC0415
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec  # noqa: PLC0415
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder, UtilityResult  # noqa: PLC0415

    from open_instruct.vllm_worker_extension import KVCacheWorkerExtension  # noqa: PLC0415

    monkeypatch.setattr(envs, "VLLM_ALLOW_INSECURE_SERIALIZATION", False)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    cache = KVCacheConfig(num_blocks=15, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)])
    worker = KVCacheWorkerExtension()
    worker.model_runner = SimpleNamespace(kv_cache_config=cache)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
    )

    # Each complete request uses four blocks. Fifteen allocated blocks fit three requests.
    capacity = worker.get_kv_cache_concurrency()
    assert type(capacity) is int and capacity == 3
    encoded = MsgpackEncoder().encode(UtilityResult([capacity]))
    assert MsgpackDecoder(UtilityResult).decode(encoded).result == [3]
