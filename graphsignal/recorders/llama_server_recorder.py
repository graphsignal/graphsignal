"""llama.cpp's `llama-server`: its metrics, and the recorder for the ones
Ollama starts, one per loaded model."""

import logging
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import graphsignal
import graphsignal.watcher
from graphsignal.recorders.base_recorder import BaseRecorder
from graphsignal.recorders.prometheus_scraper import (
    MetricGroup, PrometheusScraper, build_metrics_endpoint, emit_metric_groups,
    is_finite_number, iter_metric_groups)

logger = logging.getLogger('graphsignal')

# Averages over the requests that finished since the previous scrape, whoever
# made it: 0 all through a generation, and two scrapers reset each other's.
# The counters give the same rates without either problem.
SKIP_METRICS = frozenset({
    'llamacpp:prompt_tokens_seconds', 'llamacpp:predicted_tokens_seconds'})
DECODES_METRIC = 'llamacpp:n_decode'
BUSY_SLOTS_METRIC = 'llamacpp:n_busy_slots_per_decode'
# Requests in the server now. They stop being true when the process ends.
LIVE_REQUEST_GAUGES = ('llamacpp:requests_processing', 'llamacpp:requests_deferred')

# /metrics answers 503 while the model loads, which can take a minute or more;
# the first scrape should follow the load closely.
SCRAPE_MAX_DELAY_SEC = 5.0
SCRAPE_TIMEOUT_SEC = 1.0

_PROC_ROOT = '/proc'
# How long metrics wait for the model's name, from the first scrape: Ollama
# lists a model once it is loaded, which is also when /metrics first answers.
# Series are never renamed, as the old ones would linger beside the new.
MODEL_NAME_WAIT_SEC = 10.0


class LlamaServerMetrics:
    """Emits one llama-server's scraped metrics, plus a counter derived from
    them, `<prefix>:slot_steps`: the decode steps so far, each counted once per
    request it served.

    `llamacpp:tokens_predicted` moves only when a request finishes, so it
    cannot show a live rate. Slot-steps move with every step and come to about
    one per generated token (prompt batches count too; with speculative
    decoding a step yields more than one token)."""

    def __init__(self, prefix: str):
        self._slot_steps_name = f'{prefix}:slot_steps'
        self._slot_steps = 0.0

    def emit(self, body: str, tags: Optional[Dict[str, str]] = None) -> List[MetricGroup]:
        groups = list(iter_metric_groups(body))
        now_ns = time.time_ns()
        emit_metric_groups(groups, now_ns, extra_tags=tags, skip=SKIP_METRICS)

        decodes = _sample(groups, DECODES_METRIC)
        busy_slots = _sample(groups, BUSY_SLOTS_METRIC)
        if decodes is not None and busy_slots is not None:
            # Both are printed with six significant digits, so the product can
            # step back a little.
            self._slot_steps = max(self._slot_steps, decodes * busy_slots)
            graphsignal.watcher.watcher().set_counter(
                name=self._slot_steps_name, tags=dict(tags or {}),
                total=self._slot_steps, measurement_ts=now_ns)
        return groups


def _sample(groups: List[MetricGroup], name: str) -> Optional[float]:
    for group in groups:
        if group.name == name:
            sample = group.samples.get(f'{name}_total') or group.samples.get(name)
            if sample is not None and is_finite_number(sample.value):
                return sample.value
    return None


def read_argv(pid: int, proc_root: str = None) -> List[str]:
    """A process's command line, as it is now; empty when it cannot be read."""
    try:
        with open(os.path.join(proc_root or _PROC_ROOT, str(pid), 'cmdline'), 'rb') as f:
            data = f.read()
    except OSError:
        return []
    return [a.decode('utf-8', errors='replace') for a in data.rstrip(b'\0').split(b'\0')]


def parse_runner_command(argv: List[str]) -> Optional[Tuple[str, int]]:
    """(model path, port) of a llama-server that serves a model, else None:
    Ollama also starts it without one, to list devices."""
    if not argv or os.path.basename(argv[0]) != 'llama-server':
        return None
    values = {}
    for flag, value in zip(argv, argv[1:]):
        if flag in ('--model', '--port'):
            values.setdefault(flag, value)
    try:
        return values['--model'], int(values['--port'])
    except (KeyError, ValueError):
        return None


class LlamaServerRecorder(BaseRecorder):
    """Engine metrics of one model that Ollama has loaded.

    The port is the one on the process's own command line, on loopback: the
    process names its port and its role, so nothing else is ever connected to.
    Series carry `process.pid` and `model_name`; the name comes from
    `OllamaRecorder` through `models`."""

    def __init__(self, root_pid=None, pid=None, args=None, models=None,
                 proc_root: Optional[str] = None,
                 clock: Callable[[], float] = time.monotonic):
        super().__init__(root_pid=root_pid, pid=pid, args=args)
        self._models = models
        self._proc_root = proc_root
        self._clock = clock
        self._done = False
        self._blob: Optional[str] = None
        self._scraper: Optional[PrometheusScraper] = None
        self._metrics = LlamaServerMetrics('ollama')
        self._tags: Optional[Dict[str, str]] = None
        self._first_scrape_ts: Optional[float] = None
        self._live_gauges: set = set()

    @classmethod
    def observes(cls, pid: int) -> bool:
        return parse_runner_command(read_argv(pid)) is not None

    def setup(self):
        # Observed processes are decided after their exec, so the command
        # line is final; another process observed for other reasons (an older
        # Ollama's `ollama runner`) has nothing here.
        runner = parse_runner_command(read_argv(self.pid, self._proc_root))
        if runner is None:
            self._done = True
            return
        model_path, port = runner
        self._blob = os.path.basename(model_path)
        self._scraper = PrometheusScraper(
            build_metrics_endpoint(port), timeout=SCRAPE_TIMEOUT_SEC,
            max_delay=SCRAPE_MAX_DELAY_SEC)
        self._scraper.start()

    def on_tick(self):
        if self._done:
            return
        body = self._scraper.scrape()
        if body is None:
            return
        tags = self._resolve_tags()
        if tags is None:
            return
        try:
            groups = self._metrics.emit(body, tags)
        except Exception as exc:
            logger.error('Failed to parse llama-server metrics: %s', exc, exc_info=True)
            return
        self._live_gauges.update(g.name for g in groups if g.name in LIVE_REQUEST_GAUGES)

    def shutdown(self):
        # The process is gone, and so are its requests. The store keeps a
        # series for a while after its last update.
        self._done = True
        if not self._live_gauges or not graphsignal.watcher.is_configured():
            return
        watcher = graphsignal.watcher.watcher()
        if watcher.metric_store() is None:
            return
        now_ns = time.time_ns()
        for name in self._live_gauges:
            watcher.set_gauge(name=name, tags=self._tags, value=0.0, measurement_ts=now_ns)

    def _resolve_tags(self) -> Optional[Dict[str, str]]:
        if self._tags is None:
            if self._first_scrape_ts is None:
                self._first_scrape_ts = self._clock()
                if self._models is not None:
                    self._models.request(self._blob)
            name = self._models.name(self._blob) if self._models is not None else None
            if name is None:
                if self._clock() - self._first_scrape_ts < MODEL_NAME_WAIT_SEC:
                    return None
                name = short_blob_name(self._blob)
            self._tags = {'process.pid': str(self.pid), 'model_name': name}
        return self._tags


def short_blob_name(blob: str) -> str:
    """Stands in for a model name: the start of a blob's digest, or the file
    name of a model that is not a blob."""
    return blob[len('sha256-'):][:12] if blob.startswith('sha256-') else blob
