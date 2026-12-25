import os
import unittest
from unittest import mock

import graphsignal.watcher
from test.test_utils import configure_test_watcher


class RecorderWiringTest(unittest.TestCase):
    """on_target_created wires every recorder on its own: a recorder whose
    module cannot be imported, or whose constructor raises, must cost that
    one recorder and leave the rest in place."""

    def setUp(self):
        self.watcher = configure_test_watcher()
        # The pid monitor fires on_target_created on its own once it sees the
        # (own-process) target alive; stop it so the only wiring observed is
        # the explicit call under test, and start from no recorders.
        self.watcher._pid_monitor.shutdown()
        with self.watcher._recorders_lock:
            self.watcher._global_recorders.clear()

    def tearDown(self):
        graphsignal.watcher.shutdown()

    def _recorder_names(self):
        return {type(r).__name__ for r in self.watcher.recorders()}

    def test_all_recorders_wired(self):
        self.watcher.on_target_created(['python', 'app.py'])
        names = self._recorder_names()
        self.assertTrue({'HostRecorder', 'NVMLRecorder', 'AmdSmiRecorder',
                         'NicRecorder', 'DiskRecorder', 'ProcessRecorder',
                         'ShmRecorder'} <= names, names)

    def test_engine_recorder_wired_by_health_port_alone(self):
        self.watcher._metrics_port = None
        self.watcher._health_port = 8000
        self.watcher._health_path = '/health'
        self.watcher.on_target_created(['python', 'app.py'])
        engine = [r for r in self.watcher.recorders()
                  if type(r).__name__ == 'EngineRecorder']
        self.assertEqual(len(engine), 1)
        self.assertIsNone(engine[0]._scraper)
        self.assertEqual(engine[0]._health_url, 'http://127.0.0.1:8000/health')

    def test_dcgm_recorder_wired_only_with_url(self):
        self.watcher.on_target_created(['python', 'app.py'])
        self.assertNotIn('DcgmRecorder', self._recorder_names())
        with self.watcher._recorders_lock:
            self.watcher._global_recorders.clear()
        self.watcher._dcgm_exporter_url = 'http://10.0.0.7:9400/metrics'
        self.watcher.on_target_created(['python', 'app.py'])
        dcgm = [r for r in self.watcher.recorders()
                if type(r).__name__ == 'DcgmRecorder']
        self.assertEqual(len(dcgm), 1)
        self.assertEqual(dcgm[0]._scraper.endpoint, 'http://10.0.0.7:9400/metrics')

    def test_no_engine_recorder_without_ports(self):
        self.watcher._metrics_port = None
        self.watcher._health_port = None
        self.watcher.on_target_created(['python', 'app.py'])
        self.assertNotIn('EngineRecorder', self._recorder_names())

    def _child_recorder_names(self, pid):
        return {type(r).__name__ for r in self.watcher._child_recorders.get(pid, [])}

    def _observes(self, cls_name, answer):
        module = {'ShmRecorder': 'graphsignal.recorders.shm_recorder',
                  'LlamaServerRecorder': 'graphsignal.recorders.llama_server_recorder'}[cls_name]
        return mock.patch(f'{module}.{cls_name}.observes', return_value=answer)

    def test_child_recorders_wired_once_observed(self):
        with self._observes('ShmRecorder', True):
            self.watcher.on_child_created(os.getpid(), 'python worker.py')
        self.assertEqual(
            self._child_recorder_names(os.getpid()),
            {'ProcessRecorder', 'ThreadRecorder', 'ShmRecorder'})
        self.assertEqual(self.watcher.observed_pids(),
                         [self.watcher.target_pid(), os.getpid()])

    def test_child_nobody_asks_for_is_not_observed(self):
        with self._observes('ShmRecorder', False):
            self.watcher.on_child_created(os.getpid(), 'python compile_worker.py')
            self.watcher.emit_tick()
        self.assertEqual(self._child_recorder_names(os.getpid()), set())
        self.assertIn(os.getpid(), self.watcher._candidates)
        self.assertEqual(self.watcher.observed_pids(), [self.watcher.target_pid()])

    def test_candidate_observed_on_a_later_tick(self):
        # CUDA, and so the /dev/shm directory, comes after the process starts.
        with self._observes('ShmRecorder', False):
            self.watcher.on_child_created(os.getpid(), 'python worker.py')
        with self._observes('ShmRecorder', True):
            self.watcher.emit_tick()
        self.assertIn('ShmRecorder', self._child_recorder_names(os.getpid()))
        self.assertNotIn(os.getpid(), self.watcher._candidates)

    def test_terminated_candidate_is_dropped(self):
        with self._observes('ShmRecorder', False):
            self.watcher.on_child_created(os.getpid(), 'python worker.py')
        self.watcher.on_child_terminated(os.getpid())
        self.assertEqual(self.watcher._candidates, {})
        with self._observes('ShmRecorder', True):
            self.watcher.emit_tick()
        self.assertEqual(self._child_recorder_names(os.getpid()), set())

    def test_failing_check_counts_as_no(self):
        with mock.patch('graphsignal.recorders.shm_recorder.ShmRecorder.observes',
                        side_effect=OSError('gone')):
            self.watcher.on_child_created(os.getpid(), 'python worker.py')
        self.assertEqual(self._child_recorder_names(os.getpid()), set())
        self.assertIn(os.getpid(), self.watcher._candidates)

    def _wire_ollama(self):
        self.watcher._engine = 'ollama'
        self.watcher._health_host, self.watcher._health_port = '127.0.0.1', 1
        self.watcher.on_target_created('ollama serve')

    def test_ollama_probe_processes_excluded(self):
        self._wire_ollama()
        with mock.patch('graphsignal.recorders.ollama_recorder.OllamaRecorder.excludes',
                        return_value=True), self._observes('ShmRecorder', True):
            self.watcher.on_child_created(os.getpid(), 'ollama gpu-discover')
        self.assertEqual(self._child_recorder_names(os.getpid()), set())
        # Decided for good, and its termination is a no-op.
        self.assertEqual(self.watcher._candidates, {})
        self.watcher.on_child_terminated(os.getpid())

    def test_ollama_runner_observed(self):
        self._wire_ollama()
        with self._observes('LlamaServerRecorder', True):
            self.watcher.on_child_created(os.getpid(), 'llama-server --model /m/b --port 4')
        self.assertEqual(
            self._child_recorder_names(os.getpid()),
            {'ProcessRecorder', 'ThreadRecorder', 'ShmRecorder', 'LlamaServerRecorder'})

    def test_ollama_recorders_share_the_model_names(self):
        self._wire_ollama()
        with self._observes('LlamaServerRecorder', True):
            self.watcher.on_child_created(os.getpid(), '/x/llama-server --model /m/b --port 4')
        ollama = [r for r in self.watcher.recorders() if type(r).__name__ == 'OllamaRecorder']
        runner = [r for r in self.watcher.recorders() if type(r).__name__ == 'LlamaServerRecorder']
        self.assertEqual((len(ollama), len(runner)), (1, 1))
        self.assertIs(ollama[0]._models, runner[0]._models)

    def test_console_reader_knows_the_engine_and_a_dead_runner(self):
        self.watcher._engine = 'ollama'
        self.watcher.on_target_known(os.getpid())
        log = [r for r in self.watcher.recorders() if type(r).__name__ == 'LogRecorder'][-1]
        self.assertIsNotNone(log._llama_log)
        # Any child's end reaches the run-wide recorders.
        self.watcher.on_child_terminated(4242)
        log._drain()
        self.assertIn(4242, log._llama_log._gone)

    def test_console_reader_of_other_engines_keeps_no_exits(self):
        self.watcher._engine = 'vllm'
        self.watcher.on_target_known(os.getpid())
        log = [r for r in self.watcher.recorders() if type(r).__name__ == 'LogRecorder'][-1]
        self.watcher.on_child_terminated(4242)
        self.assertEqual(len(log._children_gone), 0)

    def test_failing_child_exit_hook_does_not_stop_the_others(self):
        calls = []

        class Failing:
            def on_child_terminated(self, pid):
                raise RuntimeError('boom')

        class Listening:
            def on_child_terminated(self, pid):
                calls.append(pid)

        with self.watcher._recorders_lock:
            self.watcher._global_recorders.extend([Failing(), Listening()])
        with self.assertLogs('graphsignal', level='ERROR'):
            self.watcher.on_child_terminated(4242)
        self.assertEqual(calls, [4242])
        with self.watcher._recorders_lock:
            self.watcher._global_recorders.clear()

    def test_llama_server_recorder_is_for_ollama_only(self):
        self.watcher._engine = None
        with self._observes('LlamaServerRecorder', True), self._observes('ShmRecorder', True):
            self.watcher.on_child_created(os.getpid(), 'llama-server --model /m --port 4')
        self.assertIn('ShmRecorder', self._child_recorder_names(os.getpid()))
        self.assertNotIn('LlamaServerRecorder', self._child_recorder_names(os.getpid()))

    def test_cuda_runtime_recorder_is_run_wide(self):
        self.watcher.on_target_created(['python', 'app.py'])
        self.assertIn('CudaRuntimeRecorder', self._recorder_names())
        with self._observes('ShmRecorder', True):
            self.watcher.on_child_created(os.getpid(), 'python worker.py')
        self.assertNotIn('CudaRuntimeRecorder', self._child_recorder_names(os.getpid()))

    def test_failing_import_does_not_block_the_others(self):
        import importlib
        real_import = importlib.import_module

        def failing_import(name, *args, **kwargs):
            if name == 'graphsignal.recorders.nvml_recorder':
                raise ModuleNotFoundError("No module named 'pynvml'")
            return real_import(name, *args, **kwargs)

        with mock.patch('importlib.import_module', side_effect=failing_import):
            with self.assertLogs('graphsignal', level='ERROR'):
                self.watcher.on_target_created(['python', 'app.py'])
        names = self._recorder_names()
        self.assertNotIn('NVMLRecorder', names)
        self.assertTrue({'HostRecorder', 'AmdSmiRecorder', 'ProcessRecorder',
                         'ShmRecorder'} <= names, names)

    def test_failing_constructor_does_not_block_the_others(self):
        with mock.patch('graphsignal.recorders.amdsmi_recorder.AmdSmiRecorder.__init__',
                        side_effect=RuntimeError('boom')):
            with self.assertLogs('graphsignal', level='ERROR'):
                self.watcher.on_target_created(['python', 'app.py'])
        names = self._recorder_names()
        self.assertNotIn('AmdSmiRecorder', names)
        self.assertTrue({'HostRecorder', 'NVMLRecorder', 'ProcessRecorder',
                         'ShmRecorder'} <= names, names)


if __name__ == '__main__':
    unittest.main()
