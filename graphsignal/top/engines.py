"""Engine metric name tables.

The Prometheus recorder stores each engine's metrics under their original
names (counter families lose the `_total` suffix, as prometheus_client
reports them). Engines rename metrics across versions, so every field lists
candidate names in priority order; the first one present in the payload
wins. A field with no candidate present renders as `-`; a latency the table
lists no name for is one the engine does not measure, and is left out.

Fractions (`kv_cache`, `prefix_hit`) are 0..1 in every engine that exposes
them as a gauge; vLLM v1 and llama.cpp count prefix-cache tokens instead,
listed under `prefix_hit_counters` as (hits, counters that add up to all
lookups).

A counter candidate is either a metric name or a `TaggedCounter`, which
selects the series of one family whose `tag` has one of `values`.
"""

from typing import NamedTuple, Tuple


class TaggedCounter(NamedTuple):
    name: str
    tag: str
    values: Tuple[str, ...]


# `prompt_tokens` counts only the tokens llama.cpp had to process, so the
# lookups are both counters. Releases without the cached one show no value.
_LLAMACPP_PREFIX_HIT = (
    'llamacpp:prompt_tokens_cached',
    ('llamacpp:prompt_tokens_cached', 'llamacpp:prompt_tokens'))

ENGINES = {
    'vllm': {
        'prefix': 'vllm:',
        'running': ['vllm:num_requests_running'],
        'waiting': ['vllm:num_requests_waiting'],
        'kv_cache': ['vllm:kv_cache_usage_perc', 'vllm:gpu_cache_usage_perc'],
        'prefix_hit': ['vllm:gpu_prefix_cache_hit_rate'],
        'prefix_hit_counters': ('vllm:prefix_cache_hits', ('vllm:prefix_cache_queries',)),
        'prompt_tokens': ['vllm:prompt_tokens', 'vllm:prompt_tokens_total'],
        'gen_tokens': ['vllm:generation_tokens', 'vllm:generation_tokens_total'],
        'ttft': ['vllm:time_to_first_token_seconds'],
        'tpot': ['vllm:time_per_output_token_seconds', 'vllm:inter_token_latency_seconds'],
        'e2e': ['vllm:e2e_request_latency_seconds'],
    },
    'sglang': {
        'prefix': 'sglang:',
        'running': ['sglang:num_running_reqs'],
        'waiting': ['sglang:num_queue_reqs'],
        'kv_cache': ['sglang:token_usage'],
        'prefix_hit': ['sglang:cache_hit_rate'],
        'prefix_hit_counters': None,
        # `realtime_tokens` advances on every scheduler step; the prompt and
        # generation counters only when a request finishes, so long requests
        # read as zero and then a burst. The latter are the fallback for
        # SGLang releases without `realtime_tokens`.
        'prompt_tokens': [TaggedCounter('sglang:realtime_tokens', 'mode',
                                        ('prefill_compute', 'prefill_cache')),
                          'sglang:prompt_tokens', 'sglang:prompt_tokens_total'],
        'gen_tokens': [TaggedCounter('sglang:realtime_tokens', 'mode', ('decode',)),
                       'sglang:generation_tokens', 'sglang:generation_tokens_total'],
        # SGLang also publishes the rate itself; used when the counter is absent.
        'gen_tps_gauge': ['sglang:gen_throughput'],
        'ttft': ['sglang:time_to_first_token_seconds'],
        'tpot': ['sglang:inter_token_latency_seconds', 'sglang:time_per_output_token_seconds'],
        'e2e': ['sglang:e2e_request_latency_seconds'],
    },
    'trtllm': {
        'prefix': 'trtllm_',
        'running': ['trtllm_num_requests_running'],
        'waiting': ['trtllm_num_requests_waiting'],
        'kv_cache': ['trtllm_kv_cache_usage_perc'],
        'prefix_hit': [],
        'prefix_hit_counters': None,
        'prompt_tokens': ['trtllm_prompt_tokens', 'trtllm_prompt_tokens_total'],
        'gen_tokens': ['trtllm_generation_tokens', 'trtllm_generation_tokens_total'],
        'ttft': ['trtllm_time_to_first_token_seconds'],
        'tpot': ['trtllm_time_per_output_token_seconds'],
        'e2e': ['trtllm_e2e_request_latency_seconds'],
    },
    # Before `llamacpp`: Ollama runs each model in a llama-server, so its runs
    # carry both prefixes and the first match wins.
    #
    # llama.cpp counts generated tokens when a request finishes; `slot_steps`,
    # derived by the profiler, advances with every decode step.
    'ollama': {
        'prefix': 'ollama:',
        'running': ['llamacpp:requests_processing'],
        'waiting': ['llamacpp:requests_deferred'],
        'kv_cache': [],
        'prefix_hit': [],
        'prefix_hit_counters': _LLAMACPP_PREFIX_HIT,
        'prompt_tokens': ['llamacpp:prompt_tokens', 'llamacpp:prompt_tokens_total'],
        'gen_tokens': ['ollama:slot_steps', 'llamacpp:tokens_predicted',
                       'llamacpp:tokens_predicted_total'],
        'ttft': [],
        'tpot': [],
        'e2e': ['ollama:request_duration_seconds'],
        # Gauges per loaded model, by `model_name`; 0 once it is unloaded.
        'model_size': 'ollama:model_size_bytes',
        'model_vram': 'ollama:model_vram_bytes',
        'model_context': 'ollama:model_context_length',
    },
    'llamacpp': {
        'prefix': 'llamacpp:',
        'running': ['llamacpp:requests_processing'],
        'waiting': ['llamacpp:requests_deferred'],
        'kv_cache': [],
        'prefix_hit': [],
        'prefix_hit_counters': _LLAMACPP_PREFIX_HIT,
        'prompt_tokens': ['llamacpp:prompt_tokens', 'llamacpp:prompt_tokens_total'],
        'gen_tokens': ['llamacpp:slot_steps', 'llamacpp:tokens_predicted',
                       'llamacpp:tokens_predicted_total'],
        'ttft': [],
        'tpot': [],
        'e2e': [],
    },
}


def detect_engine(metric_names):
    """Engine key whose metric prefix appears among `metric_names`, or None."""
    for engine, table in ENGINES.items():
        prefix = table['prefix']
        if any(name.startswith(prefix) for name in metric_names):
            return engine
    return None
