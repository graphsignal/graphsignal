import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from graphsignal.recorders.cuda_runtime_recorder import (
    FIRST_CHECK_SEC, GIVE_UP_SEC, CudaRuntimeRecorder, logger)

PID = 4242
LIB = '7f00-7f01 r-xp 00000000 00:00 1 '
CUDART12 = LIB + '/usr/lib/ollama/cuda_v12/libcudart.so.12.8.90\n'
CUDART13 = LIB + '/usr/lib/ollama/cuda_v13/libcudart.so.13.0.96\n'
INJ12 = LIB + '/opt/gs/graphsignal/_native/amd64-cu12/libgscuptiprof.so\n'
INJ13 = LIB + '/opt/gs/graphsignal/_native/amd64-cu13/libgscuptiprof.so\n'


class CudaRuntimeRecorderTest(unittest.TestCase):
    def setUp(self):
        self.proc_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.proc_root, ignore_errors=True)
        self.now = 100.0
        self.pids = [PID]
        self.recorder = CudaRuntimeRecorder(
            root_pid=1, pid=1, pids=lambda: self.pids,
            proc_root=self.proc_root, clock=lambda: self.now)
        self.recorder.setup()
        # First seen.
        self.recorder.on_tick()

    def _write_maps(self, text, pid=PID):
        os.makedirs(os.path.join(self.proc_root, str(pid)), exist_ok=True)
        with open(os.path.join(self.proc_root, str(pid), 'maps'), 'w') as f:
            f.write(text)

    def _tick(self, after=FIRST_CHECK_SEC):
        self.now += after
        self.recorder.on_tick()

    def _check(self, pid=PID):
        return self.recorder._checks[pid]

    def test_mismatch_warns_with_both_versions(self):
        self._write_maps(INJ13 + CUDART12)
        with self.assertLogs('graphsignal', level='WARNING') as logs:
            self._tick()
        self.assertEqual(len(logs.output), 1)
        self.assertIn('process 4242 uses CUDA 12', logs.output[0])
        self.assertIn('CUPTI 13', logs.output[0])
        self.assertIn('graphsignal[cu12]', logs.output[0])

    def test_same_mismatch_reported_once_across_processes(self):
        self._write_maps(INJ13 + CUDART12)
        with self.assertLogs('graphsignal', level='WARNING'):
            self._tick()
        self._write_maps(INJ13 + CUDART12, pid=PID + 1)
        self.pids = [PID, PID + 1]
        with patch.object(logger, 'warning') as warning:
            self._tick()
            self._tick()
        warning.assert_not_called()
        self.assertTrue(self._check(PID + 1).done)

    def test_match_is_silent_and_final(self):
        self._write_maps(INJ12 + CUDART12)
        self._tick()
        self.assertTrue(self._check().done)
        self.assertEqual(self.recorder._reported, set())

    def test_matching_runtime_among_several_is_enough(self):
        self._write_maps(INJ12 + CUDART13 + CUDART12)
        self._tick()
        self.assertEqual(self.recorder._reported, set())

    def test_waits_until_both_are_loaded(self):
        self._write_maps(CUDART12)
        self._tick()
        self.assertFalse(self._check().done)
        self._write_maps(CUDART12 + INJ13)
        # Not due yet: the interval doubled.
        self._tick(after=FIRST_CHECK_SEC)
        self.assertEqual(self.recorder._reported, set())
        with self.assertLogs('graphsignal', level='WARNING'):
            self._tick(after=FIRST_CHECK_SEC)
        self.assertEqual(self.recorder._reported, {(12, 13)})

    def test_gives_up_on_a_process_without_cuda(self):
        self._write_maps(LIB + '/usr/lib/libc.so.6\n')
        self._tick()
        self.assertFalse(self._check().done)
        self._tick(after=GIVE_UP_SEC)
        self.assertTrue(self._check().done)

    def test_process_gone(self):
        self._tick()
        self.assertTrue(self._check().done)

    def test_process_no_longer_observed_is_forgotten(self):
        self.pids = []
        self._tick()
        self.assertEqual(self.recorder._checks, {})

    def test_checks_the_watchers_observed_processes(self):
        from test.test_utils import configure_test_watcher
        import graphsignal.watcher
        watcher = configure_test_watcher()
        self.addCleanup(graphsignal.watcher.shutdown)
        recorder = CudaRuntimeRecorder(root_pid=1, pid=1, proc_root=self.proc_root)
        recorder.on_tick()
        self.assertEqual(set(recorder._checks), set(watcher.observed_pids()))


if __name__ == '__main__':
    unittest.main()
