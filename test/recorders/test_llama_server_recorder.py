import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import graphsignal.watcher
from graphsignal.recorders.engine_recorder import EngineRecorder
from graphsignal.recorders.llama_server_recorder import (
    MODEL_NAME_WAIT_SEC, LlamaServerRecorder, parse_runner_command, short_blob_name)
from graphsignal.recorders.ollama_recorder import OllamaModels
from test.test_utils import configure_test_watcher, find_metric

_BLOB = 'sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff'
_ARGV = ['/opt/lib/ollama/llama-server', '--model', f'/m/blobs/{_BLOB}',
         '--port', '41235', '--host', '127.0.0.1']


def _body(decodes='100', busy='2', running='3', predicted='64'):
    return f"""# HELP llamacpp:tokens_predicted_total Number of generation tokens processed
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total {predicted}
# HELP llamacpp:n_decode_total Total number of llama_decode() calls
# TYPE llamacpp:n_decode_total counter
llamacpp:n_decode_total {decodes}
# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s
# TYPE llamacpp:prompt_tokens_seconds gauge
llamacpp:prompt_tokens_seconds 0
# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 0
# HELP llamacpp:requests_processing Number of requests processing
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing {running}
# HELP llamacpp:n_busy_slots_per_decode Average number of busy slots per llama_decode() call
# TYPE llamacpp:n_busy_slots_per_decode gauge
llamacpp:n_busy_slots_per_decode {busy}
"""


class RunnerCommandTest(unittest.TestCase):
    def test_runner(self):
        self.assertEqual(parse_runner_command(_ARGV), (f'/m/blobs/{_BLOB}', 41235))

    def test_not_a_runner(self):
        for argv in ([], [''], ['/opt/lib/ollama/llama-server', '--list-devices'],
                     ['/opt/lib/ollama/llama-server', '--port', '41235'],
                     ['/opt/lib/ollama/llama-server', '--model', '/m', '--port', 'x'],
                     ['/usr/bin/ollama', 'runner', '--model', '/m', '--port', '4']):
            self.assertIsNone(parse_runner_command(argv), argv)

    def test_short_blob_name(self):
        self.assertEqual(short_blob_name(_BLOB), 'dde5aa3fc5ff')
        self.assertEqual(short_blob_name('model.gguf'), 'model.gguf')


class LlamaServerRecorderTest(unittest.TestCase):
    def setUp(self):
        self.watcher = configure_test_watcher()
        self.addCleanup(graphsignal.watcher.shutdown)
        self.proc_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.proc_root)
        self.now = 0.0
        self.models = OllamaModels()

    def _recorder(self, pid=71, argv=_ARGV):
        self._write_cmdline(pid, argv)
        recorder = LlamaServerRecorder(root_pid=1, pid=pid, models=self.models,
                                       proc_root=self.proc_root, clock=lambda: self.now)
        recorder.setup()
        if recorder._scraper is not None:
            recorder._scraper._next_attempt_ts = 0
        return recorder

    def _write_cmdline(self, pid, argv):
        os.makedirs(os.path.join(self.proc_root, str(pid)), exist_ok=True)
        with open(os.path.join(self.proc_root, str(pid), 'cmdline'), 'w') as f:
            f.write(''.join(a + '\0' for a in argv))

    def _tick(self, recorder, body):
        with patch.object(recorder._scraper, '_fetch', return_value=body) as fetch_m:
            recorder.on_tick()
        return fetch_m

    def _find(self, name, **tags):
        return find_metric(self.watcher.metric_store().export(), name,
                           {k.replace('_', '.') if k == 'process_pid' else k: v
                            for k, v in tags.items()})

    def test_series_carry_model_name_and_pid(self):
        self.models.set_names({_BLOB: 'llama3.2:3b'})
        recorder = self._recorder()
        fetch_m = self._tick(recorder, _body())
        fetch_m.assert_called_once_with('http://127.0.0.1:41235/metrics')
        metric = self._find('llamacpp:tokens_predicted', model_name='llama3.2:3b')
        self.assertEqual(metric.type, 'counter')
        self.assertEqual(metric.datapoint['total'], 64)
        self.assertEqual(metric.tags, {'process.pid': '71', 'model_name': 'llama3.2:3b'})

    def test_rate_gauges_dropped(self):
        self.models.set_names({_BLOB: 'm'})
        self._tick(self._recorder(), _body())
        self.assertIsNone(self._find('llamacpp:prompt_tokens_seconds'))
        self.assertIsNone(self._find('llamacpp:predicted_tokens_seconds'))
        self.assertEqual(self._find('llamacpp:requests_processing').datapoint['value'], 3)

    def test_slot_steps_never_decrease(self):
        self.models.set_names({_BLOB: 'm'})
        recorder = self._recorder()
        totals = []
        # 1.23457e+06 × 3.99999 is below 1.23457e+06 × 4: rounding alone.
        for decodes, busy in (('100', '2'), ('1.23457e+06', '4'), ('1.23457e+06', '3.99999'),
                              ('1.23458e+06', '4')):
            self._tick(recorder, _body(decodes=decodes, busy=busy))
            totals.append(self._find('ollama:slot_steps', model_name='m').datapoint['total'])
        self.assertEqual(totals, [200, 4938280, 4938280, 4938320])

    def test_two_runners_stay_apart(self):
        self.models.set_names({_BLOB: 'a', 'sha256-b': 'b'})
        self._tick(self._recorder(pid=71), _body(running='1'))
        argv = list(_ARGV)
        argv[2] = '/m/blobs/sha256-b'
        self._tick(self._recorder(pid=72, argv=argv), _body(running='5'))
        self.assertEqual(self._find('llamacpp:requests_processing', model_name='a')
                         .datapoint['value'], 1)
        self.assertEqual(self._find('llamacpp:requests_processing', model_name='b')
                         .datapoint['value'], 5)

    def test_waits_for_the_name_and_then_uses_the_digest(self):
        recorder = self._recorder()
        # Loading, for longer than the wait: /metrics answers 503, and the
        # name is not asked for yet.
        with patch.object(recorder._scraper, '_fetch', side_effect=OSError('503')):
            recorder.on_tick()
        self.assertFalse(self.models.waiting())
        self.now = 3 * MODEL_NAME_WAIT_SEC
        recorder._scraper._next_attempt_ts = 0
        self._tick(recorder, _body())
        self.assertTrue(self.models.waiting())
        self.assertIsNone(self._find('ollama:slot_steps'))
        self.now += MODEL_NAME_WAIT_SEC
        self._tick(recorder, _body())
        self.assertIsNotNone(self._find('ollama:slot_steps', model_name='dde5aa3fc5ff'))
        # A name that comes later does not start a second set of series.
        self.models.set_names({_BLOB: 'late'})
        self._tick(recorder, _body())
        self.assertIsNone(self._find('ollama:slot_steps', model_name='late'))

    def test_observes_runners_only(self):
        self._write_cmdline(71, _ARGV)
        self._write_cmdline(72, ['/opt/lib/ollama/llama-server', '--list-devices'])
        self._write_cmdline(73, ['/usr/bin/ollama', 'serve'])
        with patch('graphsignal.recorders.llama_server_recorder._PROC_ROOT', self.proc_root):
            self.assertTrue(LlamaServerRecorder.observes(71))
            self.assertFalse(LlamaServerRecorder.observes(72))
            self.assertFalse(LlamaServerRecorder.observes(73))
            self.assertFalse(LlamaServerRecorder.observes(99))

    def test_other_child_is_left_alone(self):
        # Observed for another recorder's sake: an older Ollama's runner.
        recorder = self._recorder(argv=['/usr/bin/ollama', 'runner'])
        self.assertTrue(recorder._done)
        self.assertIsNone(recorder._scraper)
        recorder.on_tick()

    def test_vanished_process(self):
        recorder = LlamaServerRecorder(root_pid=1, pid=99, models=self.models,
                                       proc_root=self.proc_root, clock=lambda: self.now)
        recorder.setup()
        recorder.on_tick()
        recorder.shutdown()

    def test_no_request_is_running_once_the_process_ends(self):
        self.models.set_names({_BLOB: 'm'})
        recorder = self._recorder()
        self._tick(recorder, _body(running='3'))
        recorder.shutdown()
        self.assertEqual(self._find('llamacpp:requests_processing').datapoint['value'], 0)
        # Totals stay as they were.
        self.assertEqual(self._find('llamacpp:tokens_predicted').datapoint['total'], 64)


class StandaloneLlamaServerTest(unittest.TestCase):
    def setUp(self):
        self.watcher = configure_test_watcher()
        self.addCleanup(graphsignal.watcher.shutdown)

    def test_engine_recorder_derives_slot_steps(self):
        recorder = EngineRecorder(root_pid=1, pid=1, metrics_port=8080, engine='llamacpp')
        recorder._scraper._next_attempt_ts = 0
        with patch.object(recorder._scraper, '_fetch', return_value=_body()):
            recorder.on_tick()
        exported = self.watcher.metric_store().export()
        self.assertEqual(find_metric(exported, 'llamacpp:slot_steps').datapoint['total'], 200)
        self.assertIsNone(find_metric(exported, 'llamacpp:predicted_tokens_seconds'))
        self.assertIsNone(find_metric(exported, 'ollama:slot_steps'))

    def test_other_engines_do_not(self):
        recorder = EngineRecorder(root_pid=1, pid=1, metrics_port=8000, engine='vllm')
        self.assertIsNone(recorder._llama_server_metrics)
