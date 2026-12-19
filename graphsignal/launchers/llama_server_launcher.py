import logging
import os
from typing import List, Tuple

from graphsignal.launchers.base_launcher import BaseLauncher
from graphsignal.launchers.command_utils import (
    extract_host, extract_port, resolve_executable as _resolve,
    resolve_probe_host)
from graphsignal.launchers.supervisor import launch_supervised
from graphsignal.profilers.cupti_profiler import CuptiProfiler
from graphsignal.profilers.rocm_profiler import RocmProfiler

logger = logging.getLogger('graphsignal')

DEFAULT_PORT = 8080
# 503 while the model loads, 200 from then on; no GPU work, no API key needed.
HEALTH_PATH = '/health'
# Names the engine to the watcher: a key of recorders/engine_specs.py.
ENGINE = 'llamacpp'
# Serves Prometheus /metrics (off by default) without a change to the command
# line.
METRICS_ENV_VAR = 'LLAMA_ARG_ENDPOINT_METRICS'


class LlamaServerLauncher(BaseLauncher):
    """llama.cpp's server, run directly: `llama-server`, or `llama serve`, the
    same server in llama.cpp's combined binary. Ollama starts its own, which is
    the Ollama launcher's business."""

    def match(self) -> bool:
        name = self.executable_name()
        return name == 'llama-server' or (
            name == 'llama' and self.args[1:2] == ['serve'])

    def launch(self) -> None:
        executable = _resolve(self.args[0])
        if not executable:
            raise FileNotFoundError(f'executable not found: {self.args[0]}')

        CuptiProfiler.setup_env_vars(cuda_graph_trace=self.cuda_graph_trace)
        RocmProfiler.setup_env_vars(cuda_graph_trace=self.cuda_graph_trace,
                                    rocm_kernel_trace=self.rocm_kernel_trace)
        os.environ.setdefault(METRICS_ENV_VAR, '1')

        host, port = resolve_address(self.args)

        logger.debug('LlamaServerLauncher launch: %s %s', executable, self.args[1:])
        launch_supervised([executable] + self.args[1:],
                          metrics_port=self.metrics_port if self.metrics_port is not None else port,
                          metrics_host=host,
                          health_port=port,
                          health_path=HEALTH_PATH,
                          health_host=host,
                          engine=ENGINE,
                          dcgm_exporter_url=self.dcgm_exporter_url,
                          listen_host=self.listen_host,
                          listen_port=self.listen_port)


def resolve_address(args: List[str]) -> Tuple[str, int]:
    """The (host, port) to reach the server on: the flags, then llama.cpp's
    own environment variables, then its defaults."""
    try:
        env_port = int(os.environ.get('LLAMA_ARG_PORT') or DEFAULT_PORT)
    except ValueError:
        env_port = DEFAULT_PORT
    if extract_host(args) is None and os.environ.get('LLAMA_ARG_HOST'):
        args = args + ['--host', os.environ['LLAMA_ARG_HOST']]
    return resolve_probe_host(args), extract_port(args, default=env_port)
