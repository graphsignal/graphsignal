"""The default `deployment.id` of an engine run.

A deployment is one configuration of a workload put live: the same id on every
instance that runs it, kept across restarts, new when the configuration
changes. Without `GRAPHSIGNAL_DEPLOYMENT_ID`, the launcher of an inference
engine names one from what it can see at launch, as `<engine>-<model>-<hash>`
(`vllm-qwen3-8b-3f9a2c1e`; Ollama, whose models are not on its command line,
gets `ollama-<hash>`). The hash covers:

- the command line after the executable, without the flags that differ
  between instances of one configuration (address, port, node rank, …) and
  without credentials, so a rotated key is not a new deployment;
- the contents of a configuration file given on it (`--config`), not its path;
- the engine's own environment variables (`VLLM_*`, `OLLAMA_*`, …), with the
  same exclusions;
- the engine's version: the installed Python package for vLLM, SGLang and
  TensorRT-LLM, the executable's digest for Ollama and llama.cpp.

What it cannot see is new weights under the same model name: a re-pulled
Ollama model, a new revision of a Hugging Face repo. A rollout that changes
only those keeps its id unless the variable is set.

Never raises: a run with no default is better than a run that did not start.
"""

import hashlib
import importlib.metadata
import json
import logging
import os
import re
from typing import Dict, List, Mapping, Optional

from graphsignal.watcher.pid_monitor import CREDENTIAL_NAME_RE

logger = logging.getLogger('graphsignal')

ENV_VAR = 'GRAPHSIGNAL_DEPLOYMENT_ID'

# Flags whose value differs between instances of one configuration. Names are
# compared with dashes for underscores (`--dist_init_addr` is the same flag).
PER_INSTANCE_FLAGS = frozenset({
    'host', 'port', 'rank', 'node-rank', 'dist-init-addr', 'nccl-init-addr',
    'master-addr', 'master-port', 'data-parallel-rank',
    'data-parallel-start-rank', 'data-parallel-address',
    'data-parallel-rpc-port',
})
# Flags naming a file whose contents are configuration.
CONFIG_FILE_FLAGS = frozenset({'config', 'config-file', 'extra-llm-api-options'})
MAX_CONFIG_FILE_BYTES = 1024 * 1024
# Executables larger than this are hashed by size and the first part alone.
MAX_EXECUTABLE_DIGEST_BYTES = 512 * 1024 * 1024

# Environment variable names that are an address or a port.
_PER_INSTANCE_ENV_RE = re.compile(r'_(HOST|PORT|ADDR|ADDRESS|IP|HOST_IP)$')

_ENV_PREFIXES = {
    'vllm': ('VLLM_',),
    'sglang': ('SGLANG_', 'SGL_'),
    'trtllm': ('TRTLLM_', 'TLLM_'),
    'ollama': ('OLLAMA_',),
    'llamacpp': ('LLAMA_ARG_',),
}
# Python distributions whose version is the engine's.
_DISTRIBUTIONS = {
    'vllm': ('vllm',),
    'sglang': ('sglang',),
    'trtllm': ('tensorrt_llm', 'tensorrt-llm'),
}
# Flags naming the model, in order of preference.
_MODEL_FLAGS = {
    'vllm': ('model',),
    'sglang': ('model-path', 'model'),
    'trtllm': ('model',),
    'llamacpp': ('model', 'm', 'hf-repo', 'hf', 'hfr'),
}
_MODEL_ENV_VARS = {
    'llamacpp': ('LLAMA_ARG_MODEL', 'LLAMA_ARG_HF_REPO'),
}
# Engines that take the model as the first positional argument.
_POSITIONAL_MODEL = frozenset({'vllm', 'trtllm'})
# Words before the model: subcommands, and the server `trtllm-llmapi-launch`
# runs.
_SUBCOMMANDS = frozenset({'serve', 'start', 'trtllm-serve'})
_MAX_SLUG_LEN = 32
_HASH_LEN = 8


def default_deployment_id(engine: Optional[str], argv: List[str],
                          env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The default id for a run of `engine` (a launcher's engine name) started
    with `argv` (the resolved executable first), or None for no default."""
    if env is None:
        env = os.environ
    if not engine or engine not in _ENV_PREFIXES or not argv:
        return None
    try:
        fingerprint = {
            'engine': engine,
            'args': _config_args(argv[1:]),
            'env': _config_env(engine, env),
            'version': _engine_version(engine, argv[0]),
        }
        digest = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True).encode('utf-8')).hexdigest()
        parts = [engine]
        slug = model_slug(_model(engine, argv[1:], env))
        if slug:
            parts.append(slug)
        parts.append(digest[:_HASH_LEN])
        return '-'.join(parts)
    except Exception:
        logger.debug('Default deployment id failed', exc_info=True)
        return None


def model_slug(model: Optional[str]) -> str:
    """`Qwen/Qwen3-8B` → `qwen3-8b`, `/models/llama-3.2-1b.Q4_K_M.gguf` →
    `llama-3.2-1b.q4-k-m`: the last path component, lower case, with anything
    but letters, digits and dots turned into dashes."""
    if not model:
        return ''
    name = model.rstrip('/').rsplit('/', 1)[-1]
    if name.lower().endswith('.gguf'):
        name = name[:-len('.gguf')]
    slug = re.sub(r'[^a-z0-9.]+', '-', name.lower()).strip('-.')
    return slug[:_MAX_SLUG_LEN].rstrip('-.')


def _flag_name(arg: str) -> Optional[str]:
    if not arg.startswith('-') or arg in ('-', '--'):
        return None
    return arg.lstrip('-').split('=', 1)[0].replace('_', '-').lower()


def _takes_next(args: List[str], i: int) -> bool:
    """Whether the flag at `i`, written without `=`, has its value next."""
    return '=' not in args[i] and i + 1 < len(args) and not args[i + 1].startswith('-')


def _config_args(args: List[str]) -> List[str]:
    """The arguments that are configuration, `--flag=value` written as
    `--flag value`, so the two spellings are one configuration."""
    split = []
    for arg in args:
        if _flag_name(arg) is not None and '=' in arg:
            split.extend(arg.split('=', 1))
        else:
            split.append(arg)
    out = []
    i = 0
    while i < len(split):
        arg = split[i]
        name = _flag_name(arg)
        has_next = name is not None and _takes_next(split, i)
        if name is not None and (name in PER_INSTANCE_FLAGS or CREDENTIAL_NAME_RE.match(name)):
            i += 2 if has_next else 1
            continue
        out.append(arg)
        if name in CONFIG_FILE_FLAGS and has_next:
            out.append(_file_digest(split[i + 1]))
            i += 2
            continue
        i += 1
    return out


def _file_digest(path: str) -> str:
    """The digest of a configuration file's contents; the path itself when
    it cannot be read."""
    try:
        with open(path, 'rb') as f:
            data = f.read(MAX_CONFIG_FILE_BYTES + 1)
    except OSError:
        return path
    if len(data) > MAX_CONFIG_FILE_BYTES:
        return path
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def _config_env(engine: str, env: Mapping[str, str]) -> Dict[str, str]:
    prefixes = _ENV_PREFIXES[engine]
    return {
        name: value for name, value in env.items()
        if name.startswith(prefixes)
        and not _PER_INSTANCE_ENV_RE.search(name)
        and not CREDENTIAL_NAME_RE.match(name)
    }


def _engine_version(engine: str, executable: str) -> Optional[str]:
    for dist in _DISTRIBUTIONS.get(engine, ()):
        try:
            return importlib.metadata.version(dist)
        except Exception:
            continue
    if engine in ('ollama', 'llamacpp'):
        return _executable_digest(executable)
    return None


def _executable_digest(executable: str) -> Optional[str]:
    try:
        path = os.path.realpath(executable)
        size = os.path.getsize(path)
        h = hashlib.sha256()
        remaining = MAX_EXECUTABLE_DIGEST_BYTES
        with open(path, 'rb') as f:
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
        return '%d:%s' % (size, h.hexdigest())
    except OSError:
        return None


def _model(engine: str, args: List[str], env: Mapping[str, str]) -> Optional[str]:
    flags = _MODEL_FLAGS.get(engine, ())
    found = {}
    for i, arg in enumerate(args):
        name = _flag_name(arg)
        if name in flags and name not in found:
            if '=' in arg:
                found[name] = arg.split('=', 1)[1]
            elif _takes_next(args, i):
                found[name] = args[i + 1]
    for name in flags:
        if found.get(name):
            return found[name]
    for name in _MODEL_ENV_VARS.get(engine, ()):
        if env.get(name):
            return env[name]
    if engine in _POSITIONAL_MODEL:
        for arg in args:
            if arg in _SUBCOMMANDS:
                continue
            return None if arg.startswith('-') else arg
    return None
