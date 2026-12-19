"""Warns when a process got the CUPTI library of another CUDA major version.

The launcher picks the injection library (`libgscuptiprof.so`, built against
one major version of CUPTI) before the workload starts, so it can be wrong
about the CUDA runtime the workload then loads. CUPTI of another major runs
without an error and silently misses most of the GPU work. Both libraries are
visible in `/proc/<pid>/maps`, so each observed process is checked once it has
loaded them. No metrics are emitted: a mismatch is a warning, which the
watcher's log handler puts into the `errors` of `/signals`.
"""

import logging
import re
import time
from typing import Callable, Dict, Iterable, Optional, Set, Tuple

import graphsignal.watcher
from graphsignal.recorders.base_recorder import BaseRecorder

logger = logging.getLogger('graphsignal')

_PROC_ROOT = '/proc'

# The check repeats until both libraries are loaded, less and less often, and
# gives up on a process that has not loaded them by then.
FIRST_CHECK_SEC = 2.0
MAX_CHECK_INTERVAL_SEC = 60.0
GIVE_UP_SEC = 600.0

_CUDART_RE = re.compile(r'/libcudart\.so\.(\d+)')
# graphsignal/_native/<arch>-cu<major>/libgscuptiprof.so
_INJECTION_RE = re.compile(r'-cu(\d+)/libgscuptiprof\.so')


class _Check:
    """Where the check of one process stands."""

    def __init__(self, now: float):
        self.interval = FIRST_CHECK_SEC
        self.next_check = now + FIRST_CHECK_SEC
        self.give_up_at = now + GIVE_UP_SEC
        self.done = False


class CudaRuntimeRecorder(BaseRecorder):
    """One per run: checks every observed process, the target and the
    descendants the watcher observes, from when it is first seen. A mismatch
    is warned about once per (runtime, profiler) pair: an engine restarting
    its workers repeats the same one."""

    def __init__(self, root_pid=None, pid=None, args=None,
                 pids: Optional[Callable[[], Iterable[int]]] = None,
                 proc_root: str = _PROC_ROOT, clock=time.monotonic):
        super().__init__(root_pid=root_pid, pid=pid, args=args)
        self._pids = pids
        self._proc_root = proc_root
        self._clock = clock
        self._reported: Set[Tuple[int, int]] = set()
        self._checks: Dict[int, _Check] = {}

    def _observed_pids(self) -> Iterable[int]:
        if self._pids is not None:
            return self._pids()
        if graphsignal.watcher.is_configured():
            return graphsignal.watcher.watcher().observed_pids()
        return [self.pid] if self.pid is not None else []

    def on_tick(self):
        now = self._clock()
        pids = set(self._observed_pids())
        for pid in list(self._checks):
            if pid not in pids:
                del self._checks[pid]
        for pid in pids:
            check = self._checks.get(pid)
            if check is None:
                self._checks[pid] = _Check(now)
                continue
            if check.done or now < check.next_check:
                continue
            check.interval = min(check.interval * 2, MAX_CHECK_INTERVAL_SEC)
            check.next_check = now + check.interval
            if self._check(pid) or now >= check.give_up_at:
                check.done = True

    def _check(self, pid: int) -> bool:
        """True when there is nothing left to look for."""
        try:
            with open(f'{self._proc_root}/{pid}/maps', encoding='utf-8',
                      errors='replace') as f:
                maps = f.read()
        except OSError:
            # Gone, or not ours to read.
            return True

        injection = _INJECTION_RE.search(maps)
        runtimes = {int(major) for major in _CUDART_RE.findall(maps)}
        if injection is None or not runtimes:
            return False

        profiler_major = int(injection.group(1))
        if profiler_major in runtimes:
            return True
        runtime_major = max(runtimes)
        if (runtime_major, profiler_major) not in self._reported:
            self._reported.add((runtime_major, profiler_major))
            logger.warning(
                'GPU kernel data is incomplete: process %s uses CUDA %s, but the '
                'profiler loaded its CUPTI %s library. Install graphsignal[cu%s] and '
                'relaunch with CUDA_VERSION=%s (for Ollama, OLLAMA_LLM_LIBRARY=cuda_v%s).',
                pid, runtime_major, profiler_major, runtime_major,
                runtime_major, runtime_major)
        return True
