import json
import logging
import os
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

import graphsignal
import graphsignal.watcher
from graphsignal.recorders.base_recorder import BaseRecorder
from graphsignal.recorders.llama_server_recorder import read_argv
from graphsignal.recorders.prometheus_scraper import format_metrics_host

logger = logging.getLogger('graphsignal')

POLL_INTERVAL_SEC = 10.0
# While a runner waits for its model's name.
NAME_POLL_INTERVAL_SEC = 1.0
REQUEST_TIMEOUT_SEC = 2.0
DEFAULT_HOST = '127.0.0.1'


class OllamaModels:
    """Which model each runner serves: the file on a runner's command line →
    the model's name. `OllamaRecorder` fills it, the runners' recorders read
    it, on different threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._names: Dict[str, str] = {}
        self._wanted: Set[str] = set()
        self.requested = threading.Event()

    def request(self, blob: str) -> None:
        with self._lock:
            if blob in self._names:
                return
            self._wanted.add(blob)
        self.requested.set()

    def name(self, blob: str) -> Optional[str]:
        with self._lock:
            return self._names.get(blob)

    def set_names(self, names: Dict[str, str]) -> None:
        with self._lock:
            self._names.update(names)
            self._wanted.difference_update(names)

    def waiting(self) -> bool:
        with self._lock:
            return bool(self._wanted)

    def give_up(self) -> None:
        with self._lock:
            self._wanted.clear()


def modelfile_blobs(modelfile: str) -> List[str]:
    """File names of the model files a Modelfile is built from: its `FROM`
    lines, the weights first and then any projector."""
    blobs = []
    for line in (modelfile or '').splitlines():
        keyword, _, value = line.strip().partition(' ')
        value = value.strip().strip('"')
        if keyword.upper() == 'FROM' and '/' in value:
            blobs.append(os.path.basename(value))
    return blobs


class OllamaRecorder(BaseRecorder):
    """The models an Ollama server has loaded, from its own API.

    `/api/ps` every 10 s gives the gauges `ollama:models_loaded` and, per
    `model_name`, `ollama:model_size_bytes`, `ollama:model_vram_bytes` (the
    part on the GPU) and `ollama:model_context_length`. `/api/show`, once per
    model, gives the file behind the name, which is all a runner's command
    line shows. Requests run on a thread of their own, so a server that hangs
    never holds up the tick."""

    # Polls in a row a wanted name may stay unknown before polling slows down.
    MAX_NAME_POLLS = 10

    def __init__(self, root_pid=None, pid=None, args=None,
                 host: Optional[str] = None, port: Optional[int] = None,
                 models: Optional[OllamaModels] = None,
                 poll_interval_sec: float = POLL_INTERVAL_SEC,
                 name_poll_interval_sec: float = NAME_POLL_INTERVAL_SEC):
        super().__init__(root_pid=root_pid, pid=pid, args=args)
        self._base_url = f'http://{format_metrics_host(host or DEFAULT_HOST)}:{int(port)}'
        self._models = models if models is not None else OllamaModels()
        self._poll_interval_sec = poll_interval_sec
        self._name_poll_interval_sec = name_poll_interval_sec
        # (name, digest) → its files, for the models seen loaded.
        self._blobs: Dict[Tuple[str, str], List[str]] = {}
        self._loaded: Set[str] = set()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @classmethod
    def excludes(cls, pid: int) -> bool:
        """The short-lived processes Ollama starts to look at the GPUs, at
        startup and before model loads: `ollama gpu-discover …`, and a
        `llama-server` given no model. They start CUDA, so they would
        otherwise be observed for their /dev/shm metrics."""
        argv = read_argv(pid)
        if not argv:
            return False
        name = os.path.basename(argv[0])
        if name == 'ollama':
            return argv[1:2] == ['gpu-discover']
        return name == 'llama-server' and '--model' not in argv

    def setup(self):
        self._thread = threading.Thread(
            target=self._loop, name='graphsignal-ollama', daemon=True)
        self._thread.start()

    def finalize(self):
        self._signal_stop()

    def shutdown(self):
        self._signal_stop()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=REQUEST_TIMEOUT_SEC + 1.0)

    def _signal_stop(self):
        self._stop.set()
        self._models.requested.set()

    def _loop(self):
        name_polls = 0
        while True:
            if self._models.waiting() and name_polls < self.MAX_NAME_POLLS:
                name_polls += 1
                self._stop.wait(self._name_poll_interval_sec)
            else:
                if name_polls >= self.MAX_NAME_POLLS:
                    self._models.give_up()
                name_polls = 0
                self._models.requested.wait(self._poll_interval_sec)
                self._models.requested.clear()
            if self._stop.is_set():
                return
            try:
                self.poll()
            except Exception as exc:
                # Not up yet, busy or gone: the health probe reports that.
                logger.debug('Failed to read loaded models from Ollama: %s', exc)

    def poll(self):
        answer = self._request('/api/ps')
        models = {}
        for model in answer.get('models') or []:
            name = model.get('name') or model.get('model')
            if name:
                models[str(name)] = model
        self._emit(models)
        self._learn_names(models)

    def _emit(self, models: Dict[str, dict]):
        if self._stop.is_set() or not graphsignal.watcher.is_configured():
            return
        watcher = graphsignal.watcher.watcher()
        now_ns = time.time_ns()
        watcher.set_gauge(name='ollama:models_loaded', value=len(models), measurement_ts=now_ns)
        for name, model in models.items():
            for metric, key in (('ollama:model_size_bytes', 'size'),
                                ('ollama:model_vram_bytes', 'size_vram'),
                                ('ollama:model_context_length', 'context_length')):
                # Ollama leaves out a context length it does not know.
                value = model.get(key)
                if isinstance(value, (int, float)):
                    watcher.set_gauge(name=metric, tags={'model_name': name},
                                      value=value, measurement_ts=now_ns)
        # An unloaded model holds no memory. Said once; the series then expires.
        for name in self._loaded - set(models):
            for metric in ('ollama:model_size_bytes', 'ollama:model_vram_bytes'):
                watcher.set_gauge(name=metric, tags={'model_name': name},
                                  value=0, measurement_ts=now_ns)
        self._loaded = set(models)

    def _learn_names(self, models: Dict[str, dict]):
        names = {}
        # Several names can share one file: the first alphabetically wins.
        for name in sorted(models, reverse=True):
            key = (name, str(models[name].get('digest') or ''))
            if key not in self._blobs:
                try:
                    shown = self._request('/api/show', {'model': name})
                except Exception as exc:
                    logger.debug('Failed to read model %s from Ollama: %s', name, exc)
                    continue
                self._blobs[key] = modelfile_blobs(shown.get('modelfile'))
            for blob in self._blobs[key]:
                names[blob] = name
        self._models.set_names(names)

    def _request(self, path: str, body: Optional[dict] = None) -> dict:
        data = json.dumps(body).encode('utf-8') if body is not None else None
        request = urllib.request.Request(
            self._base_url + path, data=data,
            headers={'Content-Type': 'application/json'} if data else {})
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SEC) as resp:
            answer = json.loads(resp.read())
        if not isinstance(answer, dict):
            raise ValueError(f'{path} did not answer a JSON object')
        return answer
