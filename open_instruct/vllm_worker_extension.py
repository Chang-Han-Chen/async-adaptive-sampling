from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config


class KVCacheWorkerExtension:
    def get_kv_cache_concurrency(self) -> int:
        """Return the capacity of this rank without sending torch dtypes over the engine socket."""
        kv_cache = self.model_runner.kv_cache_config
        if not kv_cache.kv_cache_groups:
            return self.vllm_config.scheduler_config.max_num_seqs
        capacity = get_max_concurrency_for_kv_cache_config(self.vllm_config, kv_cache)
        return max(1, int(capacity))
