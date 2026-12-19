import unittest

from graphsignal.launchers import (
    llama_server_launcher, ollama_launcher, sglang_launcher, vllm_launcher)
from graphsignal.recorders.engine_specs import engine_spec, parse_ollama_config_line

# As Ollama v0.40.15 printed it, shortened, with a proxy filled in.
_OLLAMA_LINE = (
    '"map[CUDA_VISIBLE_DEVICES: HTTPS_PROXY:http://user:secret@proxy:3128 LLAMA_ARG_FIT: '
    'OLLAMA_CONTEXT_LENGTH:0 OLLAMA_FLASH_ATTENTION:false OLLAMA_HOST:http://127.0.0.1:21434 '
    'OLLAMA_KEEP_ALIVE:5m0s OLLAMA_MODELS:/root/my models OLLAMA_NUM_PARALLEL:1 '
    'OLLAMA_ORIGINS:[http://localhost https://localhost http://localhost:* app://*] '
    'OLLAMA_VULKAN:true http_proxy:http://user:secret@proxy:3128 no_proxy:localhost]"')


class EngineSpecTest(unittest.TestCase):
    def test_vllm(self):
        spec = engine_spec('vllm')
        self.assertEqual(spec.name, 'vllm')
        self.assertEqual(spec.info_path, '/version')
        self.assertEqual(spec.config_line_marker, ' with config: ')

    def test_sglang(self):
        spec = engine_spec('sglang')
        self.assertEqual(spec.name, 'sglang')
        self.assertEqual(spec.info_path, '/get_server_info')
        self.assertIsNone(spec.config_line_marker)

    def test_none_and_unlisted(self):
        self.assertIsNone(engine_spec(None))
        self.assertIsNone(engine_spec(''))
        self.assertIsNone(engine_spec('trtllm'))

    def test_every_launcher_names_a_listed_engine(self):
        # A launcher's key with no spec would silently drop the engine resource.
        for launcher in (vllm_launcher, sglang_launcher, ollama_launcher,
                         llama_server_launcher):
            self.assertEqual(engine_spec(launcher.ENGINE).name, launcher.ENGINE)


class OllamaConfigLineTest(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(parse_ollama_config_line(_OLLAMA_LINE), {
            'LLAMA_ARG_FIT': '',
            'OLLAMA_CONTEXT_LENGTH': 0,
            'OLLAMA_FLASH_ATTENTION': False,
            'OLLAMA_HOST': 'http://127.0.0.1:21434',
            'OLLAMA_KEEP_ALIVE': '5m0s',
            'OLLAMA_MODELS': '/root/my models',
            'OLLAMA_NUM_PARALLEL': 1,
            'OLLAMA_ORIGINS': '[http://localhost https://localhost http://localhost:* app://*]',
            'OLLAMA_VULKAN': True})

    def test_proxy_credentials_are_left_out(self):
        self.assertNotIn('secret', str(parse_ollama_config_line(_OLLAMA_LINE)))

    def test_unexpected_text(self):
        for text in ('', 'map[]', '"', 'something else'):
            self.assertEqual(parse_ollama_config_line(text), {})
