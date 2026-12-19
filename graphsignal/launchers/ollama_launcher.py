import ipaddress
import logging
import os
import re
from typing import List, Optional, Tuple

from graphsignal.launchers.base_launcher import BaseLauncher
from graphsignal.launchers.command_utils import (
    _WILDCARD_HOSTS, resolve_executable as _resolve)
from graphsignal.launchers.fallback_launcher import FallbackLauncher
from graphsignal.launchers.supervisor import launch_supervised
from graphsignal.profilers.cupti_profiler import CuptiProfiler
from graphsignal.profilers.rocm_profiler import RocmProfiler

logger = logging.getLogger('graphsignal')

# `start` is Ollama's own alias of `serve`.
SERVE_COMMANDS = ('serve', 'start')
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 11434
# Answers from the HTTP server alone: no model is loaded, no GPU work.
HEALTH_PATH = '/api/version'
# Names the engine to the watcher.
ENGINE = 'ollama'
# Makes every llama-server runner serve its Prometheus /metrics (off by
# default). Runners inherit it from `ollama serve`; the command line does not
# change.
RUNNER_METRICS_ENV_VAR = 'LLAMA_ARG_ENDPOINT_METRICS'

# Ollama's CUDA 13 build covers compute capability 7.5 (Turing) and newer, and
# the CUDA 13 runtime needs a driver that supports CUDA 13.
CUDA13_MIN_COMPUTE_CAPABILITY = (7, 5)
_CUDA_VARIANT_RE = re.compile(r'^cuda_v(\d+)$')


class OllamaLauncher(BaseLauncher):
    """`ollama serve`: an HTTP server that runs each loaded model in a child
    process of its own (the runner), which is where CUDA is used."""

    def match(self) -> bool:
        return self.executable_name() == 'ollama'

    def launch(self) -> None:
        if len(self.args) < 2 or self.args[1] not in SERVE_COMMANDS:
            self._launch_client()
            return

        executable = _resolve(self.args[0])
        if not executable:
            raise FileNotFoundError(f'executable not found: {self.args[0]}')

        CuptiProfiler.setup_env_vars(cuda_graph_trace=self.cuda_graph_trace,
                                     cuda_major=runner_cuda_major(executable))
        RocmProfiler.setup_env_vars(cuda_graph_trace=self.cuda_graph_trace,
                                    rocm_kernel_trace=self.rocm_kernel_trace)
        os.environ.setdefault(RUNNER_METRICS_ENV_VAR, '1')

        health_host, health_port = resolve_address(os.environ.get('OLLAMA_HOST'))

        logger.debug('OllamaLauncher launch: %s %s', executable, self.args[1:])
        launch_supervised([executable] + self.args[1:],
                          # Ollama itself serves no Prometheus metrics; only an
                          # explicit --metrics-port is scraped.
                          metrics_port=self.metrics_port,
                          health_port=health_port,
                          health_path=HEALTH_PATH,
                          health_host=health_host,
                          engine=ENGINE,
                          dcgm_exporter_url=self.dcgm_exporter_url,
                          listen_host=self.listen_host,
                          listen_port=self.listen_port)

    def _launch_client(self) -> None:
        logger.warning(
            "`%s` is a client of the Ollama server, which runs the models: "
            "profile the server with `graphsignal-run ollama serve`.",
            ' '.join(['ollama'] + self.args[1:2]))
        FallbackLauncher(self.args,
                         metrics_port=self.metrics_port,
                         listen_host=self.listen_host,
                         listen_port=self.listen_port,
                         cuda_graph_trace=self.cuda_graph_trace,
                         rocm_kernel_trace=self.rocm_kernel_trace,
                         dcgm_exporter_url=self.dcgm_exporter_url).launch()


def resolve_address(value: Optional[str]) -> Tuple[str, int]:
    """The (host, port) to reach the server on, from OLLAMA_HOST by Ollama's
    own rules (`envconfig.Host()`). The scheme only changes the default port
    (the server speaks plain HTTP whatever it says) and a path is ignored. A
    wildcard host becomes loopback."""
    value = (value or '').strip().strip('"\'').strip()
    default_port = DEFAULT_PORT
    scheme, sep, hostport = value.partition('://')
    if not sep:
        hostport = value
    elif scheme == 'http':
        default_port = 80
    elif scheme == 'https':
        default_port = 443
    hostport = hostport.split('/', 1)[0]

    host, port = _split_host_port(hostport)
    if host is None:
        host, port = hostport or DEFAULT_HOST, None
    host = host.strip('[]')

    try:
        port_number = int(port) if port else default_port
    except ValueError:
        port_number = default_port
    if not 0 <= port_number <= 65535:
        port_number = default_port

    if host in _WILDCARD_HOSTS or _is_unspecified(host):
        host = DEFAULT_HOST
    return host, port_number


def _split_host_port(hostport: str) -> Tuple[Optional[str], Optional[str]]:
    """`host:port` or `[ipv6]:port`; (None, None) when there is no port."""
    match = re.match(r'^(\[[^\]]*\]|[^:\[\]]*):([^:\[\]]*)$', hostport)
    return (match.group(1), match.group(2)) if match else (None, None)


def _is_unspecified(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_unspecified
    except ValueError:
        return False


def runner_cuda_major(executable: str) -> Optional[int]:
    """The CUDA major version Ollama's runners will use.

    Ollama ships CUDA runtimes of its own (`lib/ollama/cuda_v12`, `cuda_v13`)
    and picks one per machine, whatever toolkit the system has. Returns None
    when the choice is not between those (no NVIDIA GPU, or a distribution
    build against the system's CUDA), which leaves it to the usual detection.
    The watcher compares the choice with what a runner loaded and warns.
    """
    majors = bundled_cuda_majors(executable)
    if not majors:
        return None

    requested = os.environ.get('OLLAMA_LLM_LIBRARY', '').strip().strip('"\'')
    match = _CUDA_VARIANT_RE.match(requested)
    if match and int(match.group(1)) in majors:
        return int(match.group(1))

    gpus = _read_gpus()
    if gpus is None:
        return None
    driver_cuda_major, capabilities = gpus
    major = 13
    if driver_cuda_major < 13 or any(
            c < CUDA13_MIN_COMPUTE_CAPABILITY for c in capabilities):
        major = 12
    if major not in majors:
        major = max(majors)
    logger.debug('Ollama runner CUDA major: %s (bundled %s, driver CUDA %s, compute %s)',
                 major, majors, driver_cuda_major, capabilities)
    return major


def bundled_cuda_majors(executable: str) -> List[int]:
    """CUDA majors of the runtimes shipped next to the `ollama` binary."""
    exe_dir = os.path.dirname(os.path.realpath(executable))
    for lib_dir in (os.path.join(exe_dir, '..', 'lib', 'ollama'),
                    os.path.join(exe_dir, 'lib', 'ollama')):
        if os.path.isdir(lib_dir):
            matches = (_CUDA_VARIANT_RE.match(name) for name in os.listdir(lib_dir))
            return sorted(int(m.group(1)) for m in matches if m)
    return []


def _read_gpus() -> Optional[Tuple[int, List[Tuple[int, int]]]]:
    """(CUDA major the driver supports, compute capability of each GPU the
    workload may use) from NVML; None without an NVIDIA GPU or NVML."""
    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception as exc:
        logger.debug('NVML not available: %s', exc)
        return None
    try:
        driver_cuda_major = pynvml.nvmlSystemGetCudaDriverVersion_v2() // 1000
        capabilities = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            if _is_visible(index, _as_str(pynvml.nvmlDeviceGetUUID(handle))):
                capabilities.append(
                    tuple(pynvml.nvmlDeviceGetCudaComputeCapability(handle)))
        return (driver_cuda_major, capabilities) if capabilities else None
    except Exception as exc:
        logger.debug('Error reading GPUs from NVML: %s', exc)
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _is_visible(index: int, uuid: str) -> bool:
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if not visible:
        return True
    entries = [e.strip() for e in visible.split(',') if e.strip()]
    if not all(e.isdigit() or e.startswith('GPU-') for e in entries):
        # MIG instances and the like: not worth resolving for this choice.
        return True
    return str(index) in entries or any(
        e.startswith('GPU-') and uuid.startswith(e) for e in entries)


def _as_str(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
