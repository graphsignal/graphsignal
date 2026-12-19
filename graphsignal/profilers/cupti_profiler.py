import logging
import os
import platform
import re
import subprocess
import sys
from typing import Optional

logger = logging.getLogger("graphsignal")


class CuptiProfiler:
    """Holds CUPTI environment setup that must run before the target's CUDA initialization.

    Launchers call setup_env_vars() before exec'ing the target so the injection library is preloaded.
    """

    @staticmethod
    def setup_env_vars(cuda_graph_trace: Optional[str] = None,
                       cuda_major: Optional[int] = None) -> bool:
        """`cuda_major` is the CUDA major version the workload's own runtime
        uses, for a launcher that knows it (an engine bundling its runtime);
        otherwise it is detected from this environment."""
        # Set the graph-trace mode before the platform/CUDA checks: the native
        # library reads GRAPHSIGNAL_CUDA_GRAPH_TRACE at injection time, and the
        # flag must win over an inherited value regardless of whether this
        # process ends up finding CUPTI.
        _set_cuda_graph_trace(cuda_graph_trace)

        if not sys.platform.startswith("linux"):
            logger.debug("CUPTI not supported on this platform")
            return False

        if cuda_major is None:
            cuda_major = _detect_cuda_major()
        if not cuda_major:
            if _nvidia_gpu_present():
                logger.warning(
                    "GPU kernel profiling is off: an NVIDIA GPU is present but no CUDA "
                    "runtime was found. If the workload brings its own, set CUDA_VERSION "
                    "to its version (e.g. CUDA_VERSION=12) and install the matching "
                    "extra (graphsignal[cu12] or graphsignal[cu13])."
                )
            else:
                logger.debug("CUDA not available, skipping CUPTI env setup")
            return False

        if not _ensure_cuda_injection64_path(cuda_major):
            logger.debug("CUPTI profiler shared library not found")
            return False

        if not _ensure_libcupti_ld_library_path(prefer_major=cuda_major):
            logger.warning(
                "GPU kernel profiling is likely off: libcupti.so.%s not found (the workload uses CUDA %s). "
                "Install the Graphsignal Python package with the matching CUPTI extra (graphsignal[cu%s]) "
                "or a CUDA toolkit that includes CUPTI (e.g. libcupti-dev / cuda-toolkit-%s-x).",
                cuda_major, cuda_major, cuda_major, cuda_major,
            )
            # CUDA_INJECTION64_PATH stays set: a workload that loads a libcupti
            # of its own (torch ships one) still gets the injection library.
            return False

        logger.debug("CUPTI env setup complete (cuda %s)", cuda_major)
        return True


CUDA_GRAPH_TRACE_ENV_VAR = "GRAPHSIGNAL_CUDA_GRAPH_TRACE"


def _set_cuda_graph_trace(cuda_graph_trace: Optional[str]) -> None:
    """Publish the graph-trace mode to the workload's environment.

    `graphsignal-run --cuda-graph-trace` beats a value inherited from the
    environment; with no flag, whatever was inherited is left alone so the
    variable stays usable on its own. The native library validates the value
    and falls back to `graph`, so nothing is rejected here.
    """
    if not cuda_graph_trace:
        return
    os.environ[CUDA_GRAPH_TRACE_ENV_VAR] = cuda_graph_trace
    logger.debug("%s=%s", CUDA_GRAPH_TRACE_ENV_VAR, cuda_graph_trace)


def _nvidia_gpu_present() -> bool:
    # The device node, not /proc/driver/nvidia: the latter is also visible in a
    # container that was given no GPU.
    return os.path.exists('/dev/nvidiactl')


def _packaged_cupti_so_path(cuda_major: int) -> Optional[str]:
    try:
        from importlib import resources

        arch = _detect_arch_tag()

        candidate = resources.files("graphsignal").joinpath(
            "_native", f"{arch}-cu{cuda_major}", "libgscuptiprof.so"
        )
        with resources.as_file(candidate) as fp:
            if fp.exists():
                return str(fp)
            else:
                logger.debug("CUPTI profiler shared library not found for path: %s", candidate)
    except Exception:
        pass

    return None


def _detect_arch_tag() -> str:
    m = platform.machine().lower()
    if m in ("aarch64", "arm64"):
        return "arm64"
    return "amd64"


def _detect_cuda_major() -> Optional[int]:
    import ctypes.util

    for var in ('CUDA_VERSION', 'CUDA_TOOLKIT_VERSION'):
        val = os.environ.get(var, '')
        if val:
            m = re.match(r'^(\d+)', val.strip())
            if m:
                return int(m.group(1))

    torch_mod = sys.modules.get('torch')
    if torch_mod is not None:
        try:
            s = getattr(torch_mod.version, 'cuda', None)
            if isinstance(s, str):
                m = re.match(r'^(\d+)', s.strip())
                if m:
                    return int(m.group(1))
        except Exception:
            pass

    try:
        name = ctypes.util.find_library('cudart')
        if name:
            m = re.search(r'\.so\.(\d+)', name)
            if m:
                return int(m.group(1))
    except Exception:
        pass

    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH') or '/usr/local/cuda'
    search_dirs = [
        os.path.join(cuda_home, 'lib64'),
        os.path.join(cuda_home, 'lib'),
        '/usr/lib/x86_64-linux-gnu',
        '/usr/lib/aarch64-linux-gnu',
        '/usr/local/lib',
    ]
    for major in (13, 12, 11):
        for d in search_dirs:
            if os.path.isfile(os.path.join(d, f'libcudart.so.{major}')):
                return major

    return None


def _ensure_cuda_injection64_path(cuda_major: int) -> Optional[str]:
    if not sys.platform.startswith("linux"):
        return None

    existing = os.getenv("CUDA_INJECTION64_PATH")
    if existing:
        return existing

    p = _packaged_cupti_so_path(cuda_major)
    if not p:
        return None

    os.environ["CUDA_INJECTION64_PATH"] = p
    return p


def _loader_finds_libcupti(prefer_major: Optional[int]) -> bool:
    """Whether the dynamic loader finds libcupti of this major on its own."""
    import ctypes.util

    name = ctypes.util.find_library("cupti")
    if not name:
        return False
    if prefer_major not in (12, 13):
        return True
    if re.search(rf"\.so\.{prefer_major}(\.|$)", name):
        return True
    # find_library names one version; the loader cache may hold several.
    for ldconfig in ("/sbin/ldconfig", "/usr/sbin/ldconfig"):
        if not os.path.exists(ldconfig):
            continue
        try:
            out = subprocess.run([ldconfig, "-p"], capture_output=True, text=True,
                                 timeout=10).stdout
            return re.search(rf"^\s*libcupti\.so\.{prefer_major}\s", out, re.M) is not None
        except Exception as exc:
            logger.debug("Failed to read the loader cache: %s", exc)
            return False
    return False


def _ensure_libcupti_ld_library_path(*, prefer_major: Optional[int] = None) -> bool:
    sonames: tuple
    if prefer_major == 12:
        sonames = ("libcupti.so.12",)
    elif prefer_major == 13:
        sonames = ("libcupti.so.13",)
    else:
        sonames = ("libcupti.so.13", "libcupti.so.12", "libcupti.so")

    # The injection library links to one exact soname, so a libcupti of another
    # major does not do: the search goes on past it.
    def _has_libcupti(d: str) -> bool:
        return any(os.path.exists(os.path.join(d, s)) for s in sonames)

    def _prepend(lib_dir: str) -> None:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        dirs = [d for d in existing.split(":") if d]
        if lib_dir not in dirs:
            os.environ["LD_LIBRARY_PATH"] = ":".join([lib_dir] + dirs)
            logger.debug("Added CUPTI lib dir to LD_LIBRARY_PATH: %s", lib_dir)

    if _loader_finds_libcupti(prefer_major):
        return True

    try:
        import importlib.util as _iutil
        spec = _iutil.find_spec("nvidia.cuda_cupti")
        if spec and spec.submodule_search_locations:
            pkg_dir = next(iter(spec.submodule_search_locations), None)
            if pkg_dir:
                d = os.path.join(pkg_dir, "lib")
                if _has_libcupti(d):
                    _prepend(d)
                    return True
    except Exception as exc:
        logger.debug("Failed to locate nvidia.cuda_cupti package: %s", exc)

    try:
        import importlib.metadata as _meta
        dist_names = [f"nvidia-cuda-cupti-cu{prefer_major}"] if prefer_major else []
        dist_names.append("nvidia-cuda-cupti")
        for dist_name in dist_names:
            try:
                dist = _meta.distribution(dist_name)
                for f in dist.files or ():
                    if "libcupti.so" in str(f):
                        lib_dir = os.path.dirname(str(dist.locate_file(f)))
                        if _has_libcupti(lib_dir):
                            _prepend(lib_dir)
                            return True
            except _meta.PackageNotFoundError:
                continue
    except Exception as exc:
        logger.debug("Failed to locate CUPTI via importlib.metadata: %s", exc)

    cuda_home = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda"
    for base in (
        os.path.join(cuda_home, "extras", "CUPTI", "lib64"),
        os.path.join(cuda_home, "extras", "CUPTI", "lib"),
        os.path.join(cuda_home, "lib64"),
    ):
        if _has_libcupti(base):
            _prepend(base)
            return True

    return False
