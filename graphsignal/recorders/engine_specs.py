"""Where each inference engine publishes its version and configuration.

A launcher names its engine (`engine=` → `graphsignal-watch --engine`);
everything else `EngineRecorder` needs to read the `engine` resource follows
from the name and is looked up here.
"""
import re
from typing import Callable, Dict, FrozenSet, NamedTuple, Optional

# A variable in Go's print of a map, `map[KEY:value KEY:value]`. A value may
# hold spaces, and a URL after one (`[http://a https://b]`) is not a key.
_GO_MAP_KEY_RE = re.compile(r'(?:^|(?<=\s))([A-Za-z_][A-Za-z0-9_]*):(?!//)')
_OLLAMA_CONFIG_KEY_RE = re.compile(r'^(?:OLLAMA|LLAMA_ARG)_')


def parse_ollama_config_line(text: str) -> Dict[str, object]:
    """Ollama's resolved settings from its `server config` line,
    `"map[OLLAMA_NUM_PARALLEL:1 …]"`. Only Ollama's and llama.cpp's own
    variables are kept: the line also lists proxy settings, which can hold
    credentials, and the platform's GPU variables."""
    text = text.strip().replace('\\"', '"').strip('"')
    if text.startswith('map['):
        text = text[len('map['):]
    if text.endswith(']'):
        text = text[:-1]
    matches = list(_GO_MAP_KEY_RE.finditer(text))
    config = {}
    for i, match in enumerate(matches):
        if not _OLLAMA_CONFIG_KEY_RE.match(match.group(1)):
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        value = text[match.end():end].strip()
        if value in ('true', 'false'):
            value = value == 'true'
        elif re.match(r'^-?\d+$', value):
            value = int(value)
        config[match.group(1)] = value
    return config


class EngineSpec(NamedTuple):
    # The `engine.name` tag of the engine resource.
    name: str
    # HTTP path, on the health probe's host and port, that answers the
    # engine's version and configuration as a JSON object.
    info_path: str
    # Text that marks the engine's console line listing its configuration as
    # key=value pairs, which follow it. None: the engine prints no such line.
    config_line_marker: Optional[str] = None
    # Parses the text after the marker; None: the `key=value, …` form.
    config_line_parser: Optional[Callable[[str], Dict[str, object]]] = None
    # The only keys of the info answer to keep; None: all of them.
    info_keys: Optional[FrozenSet[str]] = None
    # The key of the info answer that holds the version.
    version_key: str = 'version'


_SPECS = {spec.name: spec for spec in (
    EngineSpec(
        name='vllm',
        # The version only: vLLM serves no effective configuration outside its
        # development mode. Its cache settings arrive as
        # `vllm:cache_config_info` tags.
        info_path='/version',
        # The engine core's start-up line, `Initializing a V1 LLM engine (v…)
        # with config: model=…, max_seq_len=…, tensor_parallel_size=…, …`: the
        # resolved model, parallelism and compilation settings, printed
        # whatever the mode.
        config_line_marker=' with config: '),
    EngineSpec(
        name='sglang',
        # The version and every server argument with its resolved value,
        # defaults included: the engine's effective configuration.
        info_path='/get_server_info'),
    EngineSpec(
        name='ollama',
        # The version only; the settings are on the start-up line.
        info_path='/api/version',
        config_line_marker='msg="server config" env=',
        config_line_parser=parse_ollama_config_line),
    EngineSpec(
        name='llamacpp',
        # The build, the model and the default sampling settings. It also
        # holds the whole chat template, UI state and a pairing code for
        # clients, so only configuration is taken.
        info_path='/props',
        info_keys=frozenset({
            'build_info', 'chat_template_caps', 'default_generation_settings',
            'endpoint_metrics', 'modalities', 'model_alias', 'model_ftype',
            'model_path', 'total_slots'}),
        version_key='build_info'),
)}


def engine_spec(name: Optional[str]) -> Optional[EngineSpec]:
    """The spec of the engine a launcher named; None for no engine or one
    with nothing listed here."""
    return _SPECS.get(name) if name else None
