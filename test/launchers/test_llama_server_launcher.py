import os
import unittest
from unittest.mock import patch

from graphsignal.launchers import llama_server_launcher as mod
from graphsignal.launchers.llama_server_launcher import LlamaServerLauncher, resolve_address

from test.launchers._helpers import LaunchFixture


class LlamaServerLauncherTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in list(os.environ):
            if key.startswith('LLAMA_ARG_'):
                del os.environ[key]

    def test_match(self):
        self.assertTrue(LlamaServerLauncher(['llama-server', '-m', 'x']).match())
        self.assertTrue(LlamaServerLauncher(['/app/llama-server']).match())
        self.assertTrue(LlamaServerLauncher(['/app/llama', 'serve', '-m', 'x']).match())
        self.assertFalse(LlamaServerLauncher(['llama', 'cli', '-m', 'x']).match())
        self.assertFalse(LlamaServerLauncher(['llama']).match())
        self.assertFalse(LlamaServerLauncher(['llama-cli']).match())
        self.assertFalse(LlamaServerLauncher(['ollama', 'serve']).match())

    def test_launch(self):
        args = ['llama-server', '-m', 'x.gguf', '--port', '9000', '--host', '0.0.0.0']
        with LaunchFixture(mod) as fx:
            LlamaServerLauncher(args).launch()
        # The command line is not touched; metrics are turned on by variable.
        self.assertEqual(fx.launched_argv, ['/abs/exec'] + args[1:])
        self.assertEqual(os.environ['LLAMA_ARG_ENDPOINT_METRICS'], '1')
        kwargs = fx.launch_supervised_m.call_args[1]
        self.assertEqual(kwargs['engine'], 'llamacpp')
        self.assertEqual((kwargs['metrics_host'], kwargs['metrics_port']), ('127.0.0.1', 9000))
        self.assertEqual((kwargs['health_host'], kwargs['health_port'], kwargs['health_path']),
                         ('127.0.0.1', 9000, '/health'))

    def test_launch_llama_serve(self):
        with LaunchFixture(mod) as fx:
            LlamaServerLauncher(['llama', 'serve', '-m', 'x.gguf', '--port', '9000']).launch()
        self.assertEqual(fx.launched_argv, ['/abs/exec', 'serve', '-m', 'x.gguf', '--port', '9000'])
        kwargs = fx.launch_supervised_m.call_args[1]
        self.assertEqual((kwargs['engine'], kwargs['metrics_port']), ('llamacpp', 9000))

    def test_user_choices_win(self):
        os.environ['LLAMA_ARG_ENDPOINT_METRICS'] = '0'
        with LaunchFixture(mod) as fx:
            LlamaServerLauncher(['llama-server'], metrics_port=7000).launch()
        self.assertEqual(os.environ['LLAMA_ARG_ENDPOINT_METRICS'], '0')
        kwargs = fx.launch_supervised_m.call_args[1]
        self.assertEqual((kwargs['metrics_port'], kwargs['health_port']), (7000, 8080))

    def test_address(self):
        self.assertEqual(resolve_address(['llama-server']), ('127.0.0.1', 8080))
        os.environ.update(LLAMA_ARG_PORT='8500', LLAMA_ARG_HOST='10.0.0.5')
        self.assertEqual(resolve_address(['llama-server']), ('10.0.0.5', 8500))
        self.assertEqual(resolve_address(['llama-server', '--port=81', '--host', '::']),
                         ('127.0.0.1', 81))
        os.environ['LLAMA_ARG_PORT'] = 'x'
        self.assertEqual(resolve_address(['llama-server'])[1], 8080)
