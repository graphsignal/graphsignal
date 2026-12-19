import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from graphsignal.profilers import cupti_profiler
from graphsignal.profilers.cupti_profiler import CuptiProfiler


class CuptiSetupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for var in ('CUDA_VERSION', 'CUDA_TOOLKIT_VERSION', 'CUDA_INJECTION64_PATH',
                    'LD_LIBRARY_PATH', 'CUDA_PATH'):
            os.environ.pop(var, None)
        # No CUPTI wheel or toolkit of the test machine takes part.
        os.environ['CUDA_HOME'] = self.tmp
        for target, value in (
                ('importlib.util.find_spec', None), ('sys.platform', 'linux')):
            p = patch(target, return_value=value) if value is None else patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        import importlib.metadata as metadata
        p = patch('importlib.metadata.distribution', side_effect=metadata.PackageNotFoundError)
        p.start()
        self.addCleanup(p.stop)

    def _toolkit_cupti(self, *sonames):
        lib_dir = os.path.join(self.tmp, 'extras', 'CUPTI', 'lib64')
        os.makedirs(lib_dir, exist_ok=True)
        for soname in sonames:
            open(os.path.join(lib_dir, soname), 'w').close()
        return lib_dir

    def _loader(self, name, cache=''):
        for p in (patch('ctypes.util.find_library', return_value=name),
                  patch.object(cupti_profiler.subprocess, 'run',
                               **{'return_value.stdout': cache}),):
            p.start()
            self.addCleanup(p.stop)

    def test_explicit_major_beats_the_environment(self):
        os.environ['CUDA_VERSION'] = '13.0'
        self._loader(None)
        lib_dir = self._toolkit_cupti('libcupti.so.12')
        self.assertTrue(CuptiProfiler.setup_env_vars(cuda_major=12))
        self.assertIn('-cu12/', os.environ['CUDA_INJECTION64_PATH'])
        self.assertEqual(os.environ['LD_LIBRARY_PATH'], lib_dir)

    def test_detected_major_used_without_one(self):
        os.environ['CUDA_VERSION'] = '13.0'
        self._loader('libcupti.so.13')
        self.assertTrue(CuptiProfiler.setup_env_vars())
        self.assertIn('-cu13/', os.environ['CUDA_INJECTION64_PATH'])

    def test_system_cupti_of_another_major_is_passed_over(self):
        self._loader('libcupti.so.13')
        lib_dir = self._toolkit_cupti('libcupti.so.12')
        self.assertTrue(CuptiProfiler.setup_env_vars(cuda_major=12))
        self.assertEqual(os.environ['LD_LIBRARY_PATH'], lib_dir)

    def test_second_system_cupti_found_in_the_loader_cache(self):
        self._loader('libcupti.so.13', cache=(
            '\tlibcupti.so.13 (libc6,AArch64) => /usr/lib/libcupti.so.13\n'
            '\tlibcupti.so.12 (libc6,AArch64) => /usr/lib/libcupti.so.12\n'))
        with patch('os.path.exists', return_value=True):
            self.assertTrue(cupti_profiler._loader_finds_libcupti(12))
        self.assertNotIn('LD_LIBRARY_PATH', os.environ)

    def test_only_another_major_warns_with_the_right_extra(self):
        self._loader('libcupti.so.13')
        self._toolkit_cupti('libcupti.so.13', 'libcupti.so')
        with self.assertLogs('graphsignal', level='WARNING') as logs:
            self.assertFalse(CuptiProfiler.setup_env_vars(cuda_major=12))
        self.assertIn('graphsignal[cu12]', logs.output[0])
        self.assertNotIn('LD_LIBRARY_PATH', os.environ)

    def test_gpu_without_a_cuda_runtime_warns(self):
        with patch.object(cupti_profiler, '_detect_cuda_major', return_value=None), \
                patch.object(cupti_profiler, '_nvidia_gpu_present', return_value=True), \
                self.assertLogs('graphsignal', level='WARNING') as logs:
            self.assertFalse(CuptiProfiler.setup_env_vars())
        self.assertIn('GPU kernel profiling is off', logs.output[0])

    def test_no_gpu_is_not_a_warning(self):
        with patch.object(cupti_profiler, '_detect_cuda_major', return_value=None), \
                patch.object(cupti_profiler, '_nvidia_gpu_present', return_value=False), \
                patch.object(cupti_profiler.logger, 'warning') as warning:
            self.assertFalse(CuptiProfiler.setup_env_vars())
        warning.assert_not_called()


if __name__ == '__main__':
    unittest.main()
