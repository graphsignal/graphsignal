import os
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from graphsignal.launchers import deployment
from graphsignal.launchers.deployment import default_deployment_id, model_slug

# The platform's rule for the deployment ids it copies.
ID_RE = re.compile(r'^[A-Za-z0-9._-]{1,64}$')


def _id(engine, argv, env=None, version='1.0.0'):
    with patch.object(deployment, '_engine_version', return_value=version):
        return default_deployment_id(engine, argv, env or {})


class ModelSlugTest(unittest.TestCase):
    def test_slugs(self):
        self.assertEqual(model_slug('Qwen/Qwen3-8B'), 'qwen3-8b')
        self.assertEqual(model_slug('/models/llama-3.2-1b.Q4_K_M.gguf'),
                         'llama-3.2-1b.q4-k-m')
        self.assertEqual(model_slug('/models/Qwen2.5-7B-Instruct/'), 'qwen2.5-7b-instruct')
        self.assertEqual(model_slug('unsloth/Qwen3-8B-GGUF:Q4_K_M'), 'qwen3-8b-gguf-q4-k-m')
        self.assertEqual(model_slug(None), '')
        self.assertEqual(model_slug('___'), '')
        self.assertLessEqual(len(model_slug('m' * 100)), 32)


class DefaultDeploymentIdTest(unittest.TestCase):
    def test_vllm_positional_model(self):
        value = _id('vllm', ['/usr/bin/vllm', 'serve', 'Qwen/Qwen3-8B', '--port', '8000'])
        self.assertRegex(value, r'^vllm-qwen3-8b-[0-9a-f]{8}$')

    def test_vllm_model_flag(self):
        value = _id('vllm', ['/usr/bin/vllm', 'serve', '--model=Qwen/Qwen3-8B'])
        self.assertRegex(value, r'^vllm-qwen3-8b-[0-9a-f]{8}$')

    def test_sglang_model_path(self):
        for argv in (['/bin/sglang', 'serve', '--model-path', 'Qwen/Qwen3-8B'],
                     ['/usr/bin/python3', '-m', 'sglang.launch_server',
                      '--model_path', 'Qwen/Qwen3-8B']):
            self.assertRegex(_id('sglang', argv), r'^sglang-qwen3-8b-[0-9a-f]{8}$')

    def test_trtllm_positional_model(self):
        for argv in (['/bin/trtllm-serve', 'Qwen/Qwen3-8B'],
                     ['/bin/trtllm-serve', 'serve', 'Qwen/Qwen3-8B'],
                     ['/bin/trtllm-llmapi-launch', 'trtllm-serve', 'Qwen/Qwen3-8B']):
            self.assertRegex(_id('trtllm', argv), r'^trtllm-qwen3-8b-[0-9a-f]{8}$')

    def test_llama_server_model(self):
        self.assertRegex(
            _id('llamacpp', ['/bin/llama-server', '-m', '/models/gemma-3-4b.gguf']),
            r'^llamacpp-gemma-3-4b-[0-9a-f]{8}$')
        self.assertRegex(
            _id('llamacpp', ['/bin/llama-server', '-hf', 'ggml-org/gemma-3-4b-it-GGUF']),
            r'^llamacpp-gemma-3-4b-it-gguf-[0-9a-f]{8}$')
        self.assertRegex(
            _id('llamacpp', ['/bin/llama-server'],
                env={'LLAMA_ARG_MODEL': '/models/phi-4.gguf'}),
            r'^llamacpp-phi-4-[0-9a-f]{8}$')

    def test_ollama_has_no_model(self):
        self.assertRegex(_id('ollama', ['/usr/bin/ollama', 'serve']),
                         r'^ollama-[0-9a-f]{8}$')

    def test_no_default_for_other_commands(self):
        self.assertIsNone(_id(None, ['/usr/bin/python3', 'train.py']))
        self.assertIsNone(_id('unknown', ['/usr/bin/x']))
        self.assertIsNone(_id('vllm', []))

    def test_ids_pass_the_platform_rule(self):
        argv = ['/bin/vllm', 'serve', '/very/long/path/' + 'Model-Name_' * 10]
        self.assertRegex(_id('vllm', argv), ID_RE)

    def test_same_configuration_same_id(self):
        a = _id('vllm', ['/usr/local/bin/vllm', 'serve', 'Qwen/Qwen3-8B',
                         '--host', '10.0.0.1', '--port', '8000', '--api-key', 'k1',
                         '--tensor-parallel-size', '2'],
                env={'VLLM_HOST_IP': '10.0.0.1', 'VLLM_USE_V1': '1',
                     'VLLM_API_KEY': 'a', 'PATH': '/bin', 'HOSTNAME': 'node-1'})
        b = _id('vllm', ['/opt/venv/bin/vllm', 'serve', 'Qwen/Qwen3-8B',
                         '--host=10.0.0.2', '--port=8001', '--api_key=k2',
                         '--tensor-parallel-size', '2'],
                env={'VLLM_HOST_IP': '10.0.0.2', 'VLLM_USE_V1': '1',
                     'VLLM_API_KEY': 'b', 'PATH': '/usr/bin', 'HOSTNAME': 'node-2'})
        self.assertEqual(a, b)

    def test_multi_node_ranks_share_the_id(self):
        base = ['/bin/sglang', 'serve', '--model-path', 'm', '--nnodes', '2']
        a = _id('sglang', base + ['--node-rank', '0', '--dist-init-addr', '10.0.0.1:5000'])
        b = _id('sglang', base + ['--node-rank', '1', '--dist-init-addr', '10.0.0.1:5000'])
        self.assertEqual(a, b)

    def test_configuration_changes_change_the_id(self):
        argv = ['/bin/vllm', 'serve', 'Qwen/Qwen3-8B', '--max-model-len', '8192']
        base = _id('vllm', argv)
        self.assertNotEqual(
            base, _id('vllm', ['/bin/vllm', 'serve', 'Qwen/Qwen3-8B', '--max-model-len', '4096']))
        self.assertNotEqual(base, _id('vllm', argv, env={'VLLM_ATTENTION_BACKEND': 'FLASHINFER'}))
        self.assertNotEqual(base, _id('vllm', argv, version='1.0.1'))
        self.assertNotEqual(base, _id('vllm', argv, version=None))

    def test_ollama_env_is_configuration_but_its_address_is_not(self):
        argv = ['/usr/bin/ollama', 'serve']
        base = _id('ollama', argv, env={'OLLAMA_HOST': '0.0.0.0:11434'})
        self.assertEqual(base, _id('ollama', argv, env={'OLLAMA_HOST': '127.0.0.1:11500'}))
        self.assertNotEqual(base, _id('ollama', argv, env={'OLLAMA_FLASH_ATTENTION': '1'}))

    def test_other_engines_variables_are_ignored(self):
        argv = ['/bin/sglang', 'serve', '--model-path', 'm']
        self.assertEqual(_id('sglang', argv),
                         _id('sglang', argv, env={'VLLM_USE_V1': '1', 'OLLAMA_DEBUG': '1'}))
        self.assertNotEqual(_id('sglang', argv),
                            _id('sglang', argv, env={'SGLANG_ENABLE_TORCH_COMPILE': '1'}))

    def test_never_raises(self):
        with patch.object(deployment, '_config_args', side_effect=RuntimeError('x')):
            self.assertIsNone(default_deployment_id('vllm', ['/bin/vllm', 'serve', 'm'], {}))


class ConfigFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, 'w') as f:
            f.write(text)
        return path

    def test_contents_not_path(self):
        a = self._write('a.yaml', 'max-model-len: 8192\n')
        b = self._write('b.yaml', 'max-model-len: 8192\n')
        c = self._write('c.yaml', 'max-model-len: 4096\n')
        self.assertEqual(_id('vllm', ['/bin/vllm', 'serve', 'm', '--config', a]),
                         _id('vllm', ['/bin/vllm', 'serve', 'm', '--config=' + b]))
        self.assertNotEqual(_id('vllm', ['/bin/vllm', 'serve', 'm', '--config', a]),
                            _id('vllm', ['/bin/vllm', 'serve', 'm', '--config', c]))

    def test_trtllm_options_file(self):
        a = self._write('a.yaml', 'kv_cache_config:\n  free_gpu_memory_fraction: 0.8\n')
        c = self._write('c.yaml', 'kv_cache_config:\n  free_gpu_memory_fraction: 0.5\n')
        self.assertNotEqual(
            _id('trtllm', ['/bin/trtllm-serve', 'm', '--extra_llm_api_options', a]),
            _id('trtllm', ['/bin/trtllm-serve', 'm', '--extra_llm_api_options', c]))

    def test_unreadable_file_uses_the_path(self):
        missing = os.path.join(self.tmp, 'missing.yaml')
        self.assertRegex(_id('vllm', ['/bin/vllm', 'serve', 'm', '--config', missing]),
                         r'^vllm-m-[0-9a-f]{8}$')


class EngineVersionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_python_engine_package_version(self):
        with patch.object(deployment.importlib.metadata, 'version', return_value='0.35.0') as m:
            self.assertEqual(deployment._engine_version('vllm', '/bin/vllm'), '0.35.0')
        m.assert_called_once_with('vllm')

    def test_python_engine_not_installed_here(self):
        with patch.object(deployment.importlib.metadata, 'version',
                          side_effect=deployment.importlib.metadata.PackageNotFoundError):
            self.assertIsNone(deployment._engine_version('sglang', '/bin/sglang'))

    def test_native_engine_executable_digest(self):
        exe = os.path.join(self.tmp, 'ollama')
        with open(exe, 'wb') as f:
            f.write(b'build 1')
        first = deployment._engine_version('ollama', exe)
        link = os.path.join(self.tmp, 'link')
        os.symlink(exe, link)
        self.assertEqual(deployment._engine_version('ollama', link), first)
        with open(exe, 'wb') as f:
            f.write(b'build 2')
        self.assertNotEqual(deployment._engine_version('ollama', exe), first)
        self.assertIsNone(deployment._engine_version('llamacpp', os.path.join(self.tmp, 'none')))


if __name__ == '__main__':
    unittest.main()
