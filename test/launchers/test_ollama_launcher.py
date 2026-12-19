import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from graphsignal.launchers import ollama_launcher as ollama_mod
from graphsignal.launchers.ollama_launcher import (
    OllamaLauncher, bundled_cuda_majors, resolve_address, runner_cuda_major)

from test.launchers._helpers import LaunchFixture


class OllamaMatchTest(unittest.TestCase):
    def test_matches_ollama(self):
        self.assertTrue(OllamaLauncher(['ollama', 'serve']).match())
        self.assertTrue(OllamaLauncher(['/usr/local/bin/ollama', 'start']).match())

    def test_does_not_match_other_commands(self):
        self.assertFalse(OllamaLauncher(['vllm', 'serve']).match())
        self.assertFalse(OllamaLauncher(['ollama-webui', 'serve']).match())
        self.assertFalse(OllamaLauncher([]).match())


class OllamaAddressTest(unittest.TestCase):
    def test_follows_ollama_host_rules(self):
        # The cases of Ollama's own TestHost (envconfig/config_test.go), with
        # wildcard hosts turned into loopback.
        for value, expected in (
                (None, ('127.0.0.1', 11434)),
                ('', ('127.0.0.1', 11434)),
                ('1.2.3.4', ('1.2.3.4', 11434)),
                (':1234', ('127.0.0.1', 1234)),
                ('1.2.3.4:1234', ('1.2.3.4', 1234)),
                ('example.com', ('example.com', 11434)),
                ('example.com:1234', ('example.com', 1234)),
                ('example.com:', ('example.com', 11434)),
                (':66000', ('127.0.0.1', 11434)),
                (':-1', ('127.0.0.1', 11434)),
                (':abc', ('127.0.0.1', 11434)),
                ('0.0.0.0', ('127.0.0.1', 11434)),
                ('0.0.0.0:11434', ('127.0.0.1', 11434)),
                ('[::1]', ('::1', 11434)),
                ('[::]', ('127.0.0.1', 11434)),
                ('[::]:1337', ('127.0.0.1', 1337)),
                ('::1', ('::1', 11434)),
                ('[::1]:1337', ('::1', 1337)),
                (' 1.2.3.4 ', ('1.2.3.4', 11434)),
                ('"1.2.3.4"', ('1.2.3.4', 11434)),
                (' " 1.2.3.4 " ', ('1.2.3.4', 11434)),
                ("'1.2.3.4'", ('1.2.3.4', 11434)),
                ('http://1.2.3.4', ('1.2.3.4', 80)),
                ('http://1.2.3.4:4321', ('1.2.3.4', 4321)),
                ('https://1.2.3.4', ('1.2.3.4', 443)),
                ('https://example.com/ollama', ('example.com', 443))):
            self.assertEqual(resolve_address(value), expected, value)


class OllamaCudaMajorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for var in ('OLLAMA_LLM_LIBRARY', 'CUDA_VERSION', 'CUDA_VISIBLE_DEVICES'):
            os.environ.pop(var, None)

    def _install(self, *variants):
        bin_dir = os.path.join(self.tmp, 'bin')
        os.makedirs(bin_dir, exist_ok=True)
        for variant in variants:
            os.makedirs(os.path.join(self.tmp, 'lib', 'ollama', variant))
        executable = os.path.join(bin_dir, 'ollama')
        open(executable, 'w').close()
        return executable

    def _major(self, executable, gpus):
        with patch.object(ollama_mod, '_read_gpus', return_value=gpus):
            return runner_cuda_major(executable)

    def test_bundled_runtimes_found_through_a_symlink(self):
        executable = self._install('cuda_v12', 'cuda_v13', 'vulkan', 'cuda_jetpack6')
        link = os.path.join(self.tmp, 'ollama-link')
        os.symlink(executable, link)
        self.assertEqual(bundled_cuda_majors(link), [12, 13])

    def test_driver_and_compute_capability_decide(self):
        executable = self._install('cuda_v12', 'cuda_v13')
        for gpus, expected in (
                ((13, [(8, 9)]), 13),
                ((12, [(8, 9)]), 12),             # RTX 6000 Ada, driver 570
                ((13, [(7, 5)]), 13),
                ((13, [(7, 0)]), 12),             # Volta
                ((13, [(8, 9), (6, 1)]), 12)):    # one build must cover both
            self.assertEqual(self._major(executable, gpus), expected, gpus)

    def test_only_bundled_runtimes_are_chosen(self):
        self.assertEqual(self._major(self._install('cuda_v12'), (13, [(8, 9)])), 12)

    def test_llm_library_override_wins(self):
        executable = self._install('cuda_v12', 'cuda_v13')
        os.environ['OLLAMA_LLM_LIBRARY'] = 'cuda_v12'
        self.assertEqual(self._major(executable, (13, [(8, 9)])), 12)
        os.environ['OLLAMA_LLM_LIBRARY'] = 'mlx_cuda_v13'
        self.assertEqual(self._major(executable, (12, [(8, 9)])), 12)

    def test_cuda_version_of_the_image_is_ignored(self):
        os.environ['CUDA_VERSION'] = '12.4.1'
        executable = self._install('cuda_v12', 'cuda_v13')
        self.assertEqual(self._major(executable, (13, [(8, 9)])), 13)

    def test_undecided_without_bundled_runtime_or_gpu(self):
        self.assertIsNone(self._major(self._install('rocm_v7_2'), (13, [(8, 9)])))
        shutil.rmtree(os.path.join(self.tmp, 'lib'))
        self.assertIsNone(self._major(self._install('cuda_v12', 'cuda_v13'), None))


class OllamaReadGpusTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        uuids = ['GPU-aaaa-1', b'GPU-bbbb-2']
        capabilities = [[8, 9], [6, 1]]
        self.nvml = SimpleNamespace(
            nvmlInit=lambda: None, nvmlShutdown=lambda: None,
            nvmlSystemGetCudaDriverVersion_v2=lambda: 12080,
            nvmlDeviceGetCount=lambda: 2,
            nvmlDeviceGetHandleByIndex=lambda i: i,
            nvmlDeviceGetUUID=lambda h: uuids[h],
            nvmlDeviceGetCudaComputeCapability=lambda h: capabilities[h])
        p = patch.dict('sys.modules', {'pynvml': self.nvml})
        p.start()
        self.addCleanup(p.stop)

    def test_reads_driver_and_every_gpu(self):
        self.assertEqual(ollama_mod._read_gpus(), (12, [(8, 9), (6, 1)]))

    def test_hidden_gpus_do_not_count(self):
        for visible, expected in (('0', [(8, 9)]), ('GPU-bbbb', [(6, 1)]),
                                  ('MIG-xyz', [(8, 9), (6, 1)])):
            os.environ['CUDA_VISIBLE_DEVICES'] = visible
            self.assertEqual(ollama_mod._read_gpus(), (12, expected), visible)

    def test_no_driver(self):
        def fail():
            raise RuntimeError('NVML Shared Library Not Found')
        self.nvml.nvmlInit = fail
        self.assertIsNone(ollama_mod._read_gpus())


class OllamaLaunchTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for var in ('OLLAMA_HOST', 'LLAMA_ARG_ENDPOINT_METRICS'):
            os.environ.pop(var, None)
        p = patch.object(ollama_mod, 'runner_cuda_major', return_value=12)
        p.start()
        self.addCleanup(p.stop)

    def test_launch_passes_argv_unchanged(self):
        for command in ('serve', 'start'):
            with LaunchFixture(ollama_mod) as fx:
                OllamaLauncher(['ollama', command], listen_port=18300).launch()
            fx.cupti_env_m.assert_called_once_with(cuda_graph_trace=None, cuda_major=12)
            fx.rocm_env_m.assert_called_once_with(
                cuda_graph_trace=None, rocm_kernel_trace=None)
            fx.launch_supervised_m.assert_called_once_with(
                ['/abs/exec', command],
                metrics_port=None,
                health_port=11434, health_path='/api/version', health_host='127.0.0.1',
                engine='ollama',
                dcgm_exporter_url=None, listen_host=None, listen_port=18300)

    def test_launch_turns_on_runner_metrics_unless_set(self):
        with LaunchFixture(ollama_mod):
            OllamaLauncher(['ollama', 'serve']).launch()
        self.assertEqual(os.environ['LLAMA_ARG_ENDPOINT_METRICS'], '1')
        os.environ['LLAMA_ARG_ENDPOINT_METRICS'] = '0'
        with LaunchFixture(ollama_mod):
            OllamaLauncher(['ollama', 'serve']).launch()
        self.assertEqual(os.environ['LLAMA_ARG_ENDPOINT_METRICS'], '0')

    def test_launch_probes_ollama_host(self):
        os.environ['OLLAMA_HOST'] = '0.0.0.0:8080'
        with LaunchFixture(ollama_mod) as fx:
            OllamaLauncher(['ollama', 'serve']).launch()
        kwargs = fx.launch_supervised_m.call_args[1]
        self.assertEqual((kwargs['health_host'], kwargs['health_port']), ('127.0.0.1', 8080))

    def test_client_commands_fall_back_with_a_warning(self):
        launcher = OllamaLauncher(['ollama', 'run', 'llama3.2'], metrics_port=9000)
        with LaunchFixture(ollama_mod) as fx, \
                patch.object(ollama_mod.FallbackLauncher, 'launch', autospec=True) as launch, \
                self.assertLogs('graphsignal', level='WARNING') as logs:
            launcher.launch()
        fx.launch_supervised_m.assert_not_called()
        fallback = launch.call_args[0][0]
        self.assertEqual(fallback.args, ['ollama', 'run', 'llama3.2'])
        self.assertEqual(fallback.metrics_port, 9000)
        self.assertIn('`ollama run` is a client', logs.output[0])
        self.assertNotIn('LLAMA_ARG_ENDPOINT_METRICS', os.environ)

    def test_launch_raises_when_executable_missing(self):
        with LaunchFixture(ollama_mod) as fx:
            fx.resolve_m.return_value = None
            with self.assertRaises(FileNotFoundError):
                OllamaLauncher(['ollama', 'serve']).launch()
        fx.launch_supervised_m.assert_not_called()


if __name__ == '__main__':
    unittest.main()
