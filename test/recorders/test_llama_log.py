import os
import unittest
from unittest.mock import patch

import graphsignal.watcher
from graphsignal.recorders.llama_log import (
    NS, parse_go_duration, parse_slog_line, slog_text)
from graphsignal.recorders.log_recorder import LogRecorder, classify_error
from test.test_utils import configure_test_watcher

T0 = 1_700_000_000 * NS

# Lines from Ollama v0.40.22 on an RTX 4090: a model whose KV cache does not fit.
OOM = [
    'ggml_backend_cuda_buffer_type_alloc_buffer: allocating 57344.00 MiB on device 0: cudaMalloc failed: out of memory',
    'ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA0 buffer of size 60129542144',
    'llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache',
    "srv    load_model: failed to create_context with model '/m/blobs/sha256-dde5'",
    'srv  server_run_i: exiting due to model loading error',
    'time=2026-12-16T14:01:29.665Z level=ERROR source=llama_server.go:1073 msg="llama-server terminated" error="exit status 1" exit=1',
    'time=2026-12-16T14:01:29.716Z level=INFO source=sched.go:679 msg="Load failed" model=/m/blobs/sha256-dde5 error="llama-server process has terminated: exit status 1: cudaMalloc failed: out of memory\\nggml_backend_buft_alloc_buffer_n_default: failed"',
    '[GIN] 2026/12/16 - 14:01:29 | 500 |     3.5s |       127.0.0.1 | POST     "/api/generate"',
]
ABORT = [
    '/build/ggml/src/ggml-cuda/ggml-cuda.cu:111: CUDA error',
    'CUDA error: an illegal memory access was encountered',
    '  current device: 0, in function ggml_backend_cuda_synchronize at /build/ggml-cuda.cu:2948',
    '[New LWP 21779]',
    '#3  0x0000e in ggml_abort (msg="CUDA error") from /lib/libggml-base.so',
]
TERMINATED = ('time=2026-12-16T14:02:12.229Z level=ERROR source=llama_server.go:1073 '
              'msg="llama-server terminated" error="signal: aborted (core dumped)" exit=unknown')
DIED = ('time=2026-12-16T15:24:27.499Z level=WARN source=llama_server.go:1305 '
        'msg="llama-server process no longer running" sys=139 '
        'string="signal: segmentation fault (core dumped)"')
RELOAD = ('time=2026-12-16T15:24:27.499Z level=INFO source=sched.go:318 msg="reloading model" '
          'reason="runner did not respond: llama-server process no longer running: unknown " '
          'runner.name=registry.ollama.ai/library/llama3.2:1b '
          'runner.inference="[{ID:0 Library:CUDA}]" runner.pid=38105 runner.parallel=1')


def gin(status, latency='3.5s', path='/api/generate', method='POST'):
    return (f'[GIN] 2026/12/16 - 14:02:12 | {status} | {latency:>13} |'
            f'       10.1.2.3 | {method}     "{path}"')


class ParsersTest(unittest.TestCase):
    def test_go_durations(self):
        for text, seconds in (('85.531µs', 85.531e-6), ('1.14ms', 1.14e-3), ('3.5s', 3.5),
                              ('1m20s', 80.0), ('1h0m10s', 3610.0), ('120ns', 120e-9)):
            self.assertAlmostEqual(parse_go_duration(text), seconds)
        for text in ('', '12', 'abc', '3.5s!'):
            self.assertIsNone(parse_go_duration(text))

    def test_slog(self):
        level, attrs = parse_slog_line(OOM[5])
        self.assertEqual(level, 'error')
        self.assertEqual(slog_text(attrs), 'llama-server terminated: exit status 1')
        # A quoted value that looks like an attribute, and escapes.
        _, attrs = parse_slog_line(r'time=1 level=WARN msg="a \"b\" error=no" n=1')
        self.assertEqual(attrs, {'msg': 'a "b" error=no', 'n': '1'})
        self.assertIsNone(parse_slog_line('the time=1 level=ERROR'))


class LlamaConsoleTest(unittest.TestCase):
    """Through LogRecorder, which counts and stores the entries."""
    engine = 'ollama'

    def setUp(self):
        self.watcher = configure_test_watcher()
        self.addCleanup(graphsignal.watcher.shutdown)
        self.recorder = self._recorder(self.engine)
        self.entries = []
        self.recorder._record_entry = lambda entry, stream: self.entries.append(entry)

    def _recorder(self, engine):
        return LogRecorder(root_pid=os.getpid(), pid=os.getpid(), engine=engine)

    def feed(self, lines, at=0.0, step=0.001):
        log = self.recorder._llama_log
        for i, line in enumerate(lines):
            self.recorder._record_entries(log.feed(T0 + int((at + i * step) * NS), line, 'stderr'))

    def done(self):
        self.recorder._record_entries(self.recorder._llama_log.flush())
        return {c: n for c, n in self.recorder._error_totals.items() if n}

    def test_out_of_memory_counts_once(self):
        self.feed(OOM)
        self.assertEqual(self.done(), {'gpu_oom': 1})
        self.assertEqual(self.entries[0]['message'], OOM[0])
        self.assertIn('llama-server terminated: exit status 1', self.entries[0]['exception'])
        self.assertIn('failed with HTTP 500', self.entries[0]['exception'])

    def test_abort_whose_aftermath_comes_late_counts_once(self):
        self.feed(ABORT)
        self.feed([TERMINATED, gin(500), gin(500), DIED, DIED, RELOAD], at=12)
        self.assertEqual(self.done(), {'cuda_error': 1})

    def test_second_failure_after_an_explained_one_counts(self):
        self.feed(ABORT + [TERMINATED, gin(500)])
        self.feed([gin(500)], at=5)
        self.assertEqual(self.done(), {'cuda_error': 1, 'engine': 1})

    def test_failed_requests_without_a_reason(self):
        self.feed([gin(500), gin(500)])
        self.assertEqual(self.done(), {'engine': 2})
        self.assertEqual(self.entries[0]['message'],
                         'POST /api/generate failed with HTTP 500 after 3.5s')
        self.assertNotIn('10.1.2.3', str(self.entries))

    def test_silent_crash_reported_by_the_request_counts_once(self):
        self.feed([gin(500)])
        self.recorder._llama_log.process_gone(T0 + 2 * NS, 38105)
        # Another model unloads in between.
        self.recorder._llama_log.process_gone(T0 + 300 * NS, 5)
        self.feed([DIED, DIED, RELOAD, gin(200)], at=600)
        self.assertEqual(self.done(), {'engine': 1})

    def test_silent_crash_of_a_streamed_request(self):
        # The response had begun, so the request is logged as 200.
        self.feed([gin(200)])
        self.recorder._llama_log.process_gone(T0 + 2 * NS, 38105)
        self.feed([DIED, DIED, RELOAD, gin(200)], at=600)
        self.assertEqual(self.done(), {'engine': 1})
        self.assertEqual(self.entries[0]['message'],
                         'The llama-server process of model llama3.2:1b died: '
                         'signal: segmentation fault (core dumped)')
        self.assertEqual(self.entries[0]['ts'], T0 + 2 * NS)

    def test_silent_crash_soon_after_another_failure(self):
        self.feed([gin(500)])
        self.recorder._llama_log.process_gone(T0 + 15 * NS, 38105)
        self.feed([gin(200), DIED, DIED, RELOAD], at=20)
        self.assertEqual(self.done(), {'engine': 2})

    def test_slow_abort_is_not_taken_for_a_silent_crash(self):
        self.feed(ABORT)
        self.feed([TERMINATED, gin(200)], at=20)
        self.recorder._llama_log.process_gone(T0 + 21 * NS, 38105)
        self.feed([DIED, RELOAD], at=60)
        self.assertEqual(self.done(), {'cuda_error': 1})

    def test_silent_crash_reloaded_before_it_was_noticed(self):
        self.feed([gin(200), DIED, DIED, RELOAD])
        self.assertEqual(self.done(), {'engine': 1})

    def test_unload_is_no_failure(self):
        self.recorder._llama_log.process_gone(T0, 38105)
        self.feed([gin(200), RELOAD.replace(
            'runner did not respond: llama-server process no longer running: unknown ',
            'runner options changed')], at=60)
        self.assertEqual(self.done(), {})

    def test_recovered_allocation_is_no_failure(self):
        self.feed(OOM[:2] + [
            'llama_context: compute buffer allocation failed, retrying without pipeline parallelism'])
        self.feed([gin(200)], at=3)
        self.assertEqual(self.done(), {})

    def test_failed_assert(self):
        self.feed(['/build/src/ggml.c:1234: GGML_ASSERT(a->ne[0] == b->ne[0]) failed', TERMINATED])
        self.assertEqual(self.done(), {'engine': 1})
        self.assertIn('GGML_ASSERT', self.entries[0]['message'])

    def test_ordinary_lines_are_no_errors(self):
        self.feed([
            'common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort',
            'time=2026-12-16T14:01:28Z level=INFO source=sched.go:658 msg="gpu memory" library=CUDA error_count=0',
            'time=2026-12-16T14:01:28Z level=DEBUG msg=prompt prompt="why CUDA error: out of memory?"',
            'graphsignal: cupti note: CUDA error', gin(404), gin(400), gin(499), gin(500, path='/api/pull')])
        self.assertEqual(self.done(), {})

    def test_startup_failure(self):
        self.feed(['Error: listen tcp 127.0.0.1:11434: bind: address already in use'])
        self.assertEqual(self.done(), {'engine': 1})

    def test_entry_is_published_a_second_after_it_began(self):
        with patch('time.time_ns', return_value=T0 + NS // 2):
            self.feed(OOM[:1])
            self.recorder._record_entries(self.recorder._llama_log.expire(T0 + NS // 2))
            self.assertEqual(self.entries, [])
        self.recorder._record_entries(self.recorder._llama_log.expire(T0 + NS))
        self.assertEqual(len(self.entries), 1)

    def test_request_metrics(self):
        self.feed([gin(200, '1.2s', '/api/chat'), gin(200, '1m20s', '/api/chat'),
                   gin(500, '2s', '/api/chat'), gin(200, '3ms', '/api/ps', 'GET'),
                   gin(200, '3ms', '/anything/a/client/sends')])
        self.recorder._emit_error_totals()
        metrics = self.watcher.metric_store().export()
        counts = {(m.tags['path'], m.tags['status']): m.datapoint['total']
                  for m in metrics if m.name == 'ollama:http_requests'}
        self.assertEqual(counts, {('/api/chat', '200'): 2, ('/api/chat', '500'): 1})
        durations = [m for m in metrics if m.name == 'ollama:request_duration_seconds']
        self.assertEqual(len(durations), 1)
        dp = durations[0].datapoint
        self.assertEqual((dp['bins'], dp['counts']), ([1.2, 82.0], [1, 1]))
        self.assertEqual((dp['count'], dp['min'], dp['max']), (2, 1.2, 80.0))
        self.assertAlmostEqual(dp['sum'], 81.2)

    def test_vulkan_out_of_memory(self):
        self.assertEqual(classify_error(
            'ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory'), 'gpu_oom')


class LlamaServerConsoleTest(LlamaConsoleTest):
    """The same rules hold for llama-server, whose own prefix adds a level."""
    engine = 'llamacpp'

    def test_prefixed_errors(self):
        self.feed([
            '0.04.309.001 I srv    load_model: initializing, n_slots = 4',
            '0.04.400.001 W srv  server_setup: CUDA error is only mentioned here',
            '0.04.500.001 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 57344.00 MiB on device 0: cudaMalloc failed: out of memory',
            "0.04.500.200 E srv    load_model: failed to create_context with model 'm.gguf'",
            'E srv  server_run_i: exiting due to model loading error'])
        self.assertEqual(self.done(), {'gpu_oom': 1})

    def test_later_error_is_its_own_entry(self):
        self.feed(['1.04.500.001 E srv  send_error: task id = 1, error: decode failed'])
        self.feed(['1.14.500.001 E srv  send_error: task id = 2, error: decode failed'], at=10)
        self.assertEqual(self.done(), {'engine': 2})


class OtherEnginesTest(unittest.TestCase):
    def test_slog_line_is_an_error_for_every_workload(self):
        from test.recorders.test_log_recorder import extract_all
        entries = extract_all([OOM[5], OOM[6]])
        self.assertEqual([e['message'] for e in entries], ['llama-server terminated: exit status 1'])
        self.assertIsNone(LogRecorder(pid=1, engine='vllm')._llama_log)
