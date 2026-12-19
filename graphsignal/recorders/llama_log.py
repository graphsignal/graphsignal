import bisect
import collections
import json
import re
from typing import Dict, List, Optional, Tuple

from graphsignal.signals.logs import LogStore

NS = 1_000_000_000

# One failure prints several lines, on two streams: what a model's process
# printed, what Ollama says about it, and the failed request. Lines this close
# to the first one become one entry.
JOIN_NS = 1 * NS
# A process that aborts may first dump its threads, so Ollama's own lines can
# come much later than the cause.
AFTERMATH_NS = 30 * NS
# How far a process's death, noticed up to 2 s late, can be from the lines that
# report it.
DEATH_NS = 5 * NS
MAX_GONE = 100
MAX_DETAIL_LINES = 20

# The inference routes of Ollama (server/routes.go): the only paths that
# become a tag, so a client cannot add series.
INFERENCE_PATHS = frozenset((
    '/api/generate', '/api/chat', '/api/embed', '/api/embeddings',
    '/v1/chat/completions', '/v1/completions', '/v1/embeddings',
    '/v1/responses', '/v1/responses/compact', '/v1/messages', '/v1/systemone',
    '/v1/audio/transcriptions', '/v1/audio/translations', '/v1/audio/speech',
))

# Upper bounds in seconds, 10 ms to 8200 s, at most 25% apart (the E12 series).
# The last one also takes everything above it.
DURATION_BOUNDS = tuple(
    float(f'{digits}e{exponent}') for exponent in range(-3, 3)
    for digits in (10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82))

# Go's slog text format (Ollama) and logrus:
# `time=2026-12-16T14:01:29.665Z level=ERROR source=sched.go:1 msg="…" error="…"`.
SLOG_RE = re.compile(r'^time=(?:"[^"]*"|\S+) level=([A-Za-z]+)\S*(?= |$)(.*)$')
_SLOG_ATTR_RE = re.compile(r'([^\s=]+)=("(?:[^"\\]|\\.)*"|\S*)')
_SLOG_LEVELS = {'debug': 'debug', 'info': 'info', 'warn': 'warning',
                'warning': 'warning', 'error': 'error', 'fatal': 'critical',
                'panic': 'critical'}

# Gin's request line:
# `[GIN] 2026/12/16 - 14:01:29 | 500 |  3.5s |  127.0.0.1 | POST  "/api/chat"`.
# The client's address is matched and left out.
_GIN_RE = re.compile(
    r'^\[GIN\] \S+ - \S+ \|\s*(\d{3})\s*\|\s*(\S+)\s*\|[^|]*\|\s*([A-Z]+)\s+"([^"?]*)')
_GO_DURATION_RE = re.compile(r'(\d+(?:\.\d+)?)(ns|µs|μs|us|ms|s|m|h)')
_GO_UNITS = {'ns': 1e-9, 'µs': 1e-6, 'μs': 1e-6, 'us': 1e-6, 'ms': 1e-3,
             's': 1.0, 'm': 60.0, 'h': 3600.0}

# llama.cpp's own prefix, `0.03.253.086 E srv  load_model: …`. Ollama turns it
# off for the processes it starts.
_LLAMACPP_RE = re.compile(r'^(?:\d+\.\d{2}\.\d{3}\.\d{3} )?([DIWE]) (.*)$')
# What every GGML_ABORT and failed GGML_ASSERT prints: `/src/ggml.c:12: …`.
_GGML_ABORT_RE = re.compile(r'^\S+\.(?:c|cc|cpp|cu|cuh|h|hpp|m|metal):\d+: ')
# A debugger's stack frame, printed after an abort.
_STACK_FRAME_RE = re.compile(r'^#\d+ ')
# Several GPUs: llama.cpp tries a larger buffer first and expects that this
# can fail.
_RECOVERED_MARKER = 'retrying without pipeline parallelism'

# Ollama's lines about a process that died or a load that failed. They repeat
# a cause that was printed before them.
_AFTERMATH_MESSAGES = (
    'llama-server terminated', 'llama-server completion error',
    'llama-server chat error', 'error loading llama server')
_LOAD_FAILED_MESSAGE = 'Load failed'
_RUNNER_DIED_MESSAGE = 'llama-server process no longer running'
_RELOADING_MESSAGE = 'reloading model'


def parse_slog_line(line: str) -> Optional[Tuple[Optional[str], Dict[str, str]]]:
    """(level, attributes) of a Go slog or logrus text line, else None."""
    m = SLOG_RE.match(line)
    if m is None:
        return None
    attrs = {}
    for key, value in _SLOG_ATTR_RE.findall(m.group(2)):
        if value.startswith('"'):
            try:
                value = json.loads(value)
            except ValueError:
                value = value[1:-1]
        attrs.setdefault(key, value)
    return _SLOG_LEVELS.get(m.group(1).lower()), attrs


def slog_text(attrs: Dict[str, str]) -> str:
    message = attrs.get('msg', '')
    error = attrs.get('error') or attrs.get('err')
    return f'{message}: {error}' if error else message


def parse_go_duration(text: str) -> Optional[float]:
    """Seconds of a Go duration: `85.531µs`, `3.5s`, `1m20s`."""
    parts = _GO_DURATION_RE.findall(text)
    if not parts or ''.join(n + u for n, u in parts) != text:
        return None
    return sum(float(n) * _GO_UNITS[u] for n, u in parts)


class RequestStats:
    """Finished inference requests, from Ollama's request log: how many per
    route and status, and how long the successful ones took."""

    def __init__(self):
        self.counts: Dict[Tuple[str, str], int] = {}
        self._durations: Dict[str, dict] = {}

    def add(self, path: str, status: str, seconds: Optional[float]) -> None:
        self.counts[(path, status)] = self.counts.get((path, status), 0) + 1
        # A request that fails ends early, or late for another reason.
        if seconds is None or not status.startswith('2'):
            return
        d = self._durations.setdefault(
            path, {'counts': [0] * len(DURATION_BOUNDS), 'count': 0, 'sum': 0.0,
                   'min': seconds, 'max': seconds})
        index = min(bisect.bisect_left(DURATION_BOUNDS, seconds), len(DURATION_BOUNDS) - 1)
        d['counts'][index] += 1
        d['count'] += 1
        d['sum'] += seconds
        d['min'] = min(d['min'], seconds)
        d['max'] = max(d['max'], seconds)

    def emit(self, watcher, now_ns: int) -> None:
        for (path, status), total in self.counts.items():
            watcher.set_counter(name='ollama:http_requests', total=total,
                                tags={'path': path, 'status': status},
                                measurement_ts=now_ns)
        for path, d in self._durations.items():
            filled = [(b, c) for b, c in zip(DURATION_BOUNDS, d['counts']) if c]
            watcher.set_histogram(
                name='ollama:request_duration_seconds', tags={'path': path},
                bins=[b for b, _ in filled], counts=[c for _, c in filled],
                count=d['count'], sum_val=d['sum'], min_val=d['min'],
                max_val=d['max'], measurement_ts=now_ns)


class LlamaLogReader:
    """Errors in the console of Ollama or llama-server, one entry per failure.

    `is_gpu_error(text)` says whether a line without a level reports a GPU
    failure, and `is_error_line(line)` whether a line in any other known format
    is an error. `feed`, `expire` and `flush` return the entries that are
    complete, in the form `LogRecorder` stores."""

    def __init__(self, engine: str, is_gpu_error, is_error_line):
        self._llamacpp = engine == 'llamacpp'
        self._is_gpu_error = is_gpu_error
        self._is_error_line = is_error_line
        self.requests = RequestStats()
        self._open: Optional[dict] = None
        # Ollama's lines about a failure are dropped until this time, because
        # its entry is already out.
        self._explained_until = 0
        self._explained = True
        # When the last error lines came, and when the models' processes
        # ended, by pid, and how the last one Ollama found dead did.
        self._failures = collections.deque(maxlen=50)
        self._gone: Dict[int, int] = {}
        self._death = ''

    def feed(self, ts: int, line: str, stream: str = '') -> List[dict]:
        out = self.expire(ts)
        slog = parse_slog_line(line)
        if slog is not None:
            level, attrs = slog
            message = attrs.get('msg', '')
            if level in ('error', 'critical'):
                self._error(out, ts, slog_text(attrs), stream,
                            aftermath=message in _AFTERMATH_MESSAGES)
            elif message == _LOAD_FAILED_MESSAGE and self._open is not None:
                self._join(ts, slog_text(attrs), aftermath=True)
            elif message == _RUNNER_DIED_MESSAGE:
                self._death = attrs.get('string', '')
            elif message == _RELOADING_MESSAGE and _RUNNER_DIED_MESSAGE in attrs.get('reason', ''):
                self._runner_died(out, ts, attrs, stream)
                self._death = ''
            return out

        m = _GIN_RE.match(line)
        if m is not None:
            self._request(out, ts, stream, *m.groups())
            return out

        if _RECOVERED_MARKER in line:
            if self._open is not None and not self._open['aftermath']:
                self._open = None
            return out
        text = self._error_text(line)
        if text is not None:
            self._error(out, ts, text, stream, cause=True)
        return out

    def expire(self, now: int) -> List[dict]:
        if self._open is not None and now - self._open['ts'] >= JOIN_NS:
            return [self._close()]
        return []

    def flush(self) -> List[dict]:
        return [self._close()] if self._open is not None else []

    def process_gone(self, ts: int, pid: int) -> None:
        """A process of the server has ended. A model's process ends when it
        is unloaded or crashes; only Ollama's log can tell which, and not
        before that model's next request."""
        self._gone[pid] = ts
        while len(self._gone) > MAX_GONE:
            del self._gone[next(iter(self._gone))]

    def _runner_died(self, out, ts, attrs, stream):
        # Ollama reloads a model because it found its process dead. A segfault,
        # or the kernel's out-of-memory killer, prints nothing, and a streamed
        # response has already been sent as 200, so this can be the only
        # trace. Otherwise the failure is counted already.
        pid = attrs.get('runner.pid', '')
        died = self._gone.pop(int(pid), ts) if pid.isdigit() else ts
        if self._open is not None or any(
                abs(died - t) <= DEATH_NS for t in self._failures):
            return
        self._failures.append(died)
        model = attrs.get('runner.name', '').rpartition('/')[2] or 'unknown'
        how = f': {self._death}' if self._death else ''
        out.append({'ts': died, 'exception': '', 'stream': stream,
                    'message': f'The llama-server process of model {model} died{how}'})

    def _error_text(self, line: str) -> Optional[str]:
        """The message if a line outside Ollama's own log is an error."""
        if line.startswith('graphsignal: ') or _STACK_FRAME_RE.match(line):
            return None
        if self._llamacpp:
            m = _LLAMACPP_RE.match(line)
            if m is not None:
                return m.group(2) if m.group(1) == 'E' else None
        if _GGML_ABORT_RE.match(line) or self._is_gpu_error(line) or self._is_error_line(line):
            return line
        return None

    def _request(self, out, ts, stream, status, latency, method, path):
        if method != 'POST' or path not in INFERENCE_PATHS:
            return
        self.requests.add(path, status, parse_go_duration(latency))
        if status.startswith('5'):
            self._error(out, ts, f'{method} {path} failed with HTTP {status} after {latency}',
                        stream, aftermath=True, request=True)

    def _error(self, out, ts, text, stream, cause=False, aftermath=False, request=False):
        self._failures.append(ts)
        if self._open is not None:
            # Two failed requests with no reason given are two failures.
            if not (request and self._open['request_only']):
                self._join(ts, text, aftermath)
                self._open['cause'] |= cause
                self._open['request_only'] &= request
                return
            out.append(self._close())
        elif aftermath and ts < self._explained_until:
            if not self._explained:
                self._explained = True
                self._explained_until = ts + JOIN_NS
            return
        self._open = {'ts': ts, 'message': text, 'details': [], 'stream': stream,
                      'cause': cause, 'aftermath': aftermath, 'request_only': request}

    def _join(self, ts, text, aftermath):
        self._open['aftermath'] |= aftermath
        if len(self._open['details']) < MAX_DETAIL_LINES:
            self._open['details'].append(text)

    def _close(self) -> dict:
        entry, self._open = self._open, None
        self._explained = entry['aftermath'] or not entry['cause']
        if entry['request_only']:
            self._explained_until = 0
        else:
            self._explained_until = entry['ts'] + (
                2 * JOIN_NS if self._explained else AFTERMATH_NS)
        return {
            'ts': entry['ts'],
            'message': entry['message'][:LogStore.MESSAGE_SIZE_LIMIT],
            'exception': '\n'.join(entry['details'])[:LogStore.STACK_TRACE_SIZE_LIMIT],
            'stream': entry['stream'],
        }
