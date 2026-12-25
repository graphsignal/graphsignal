#!/bin/bash
# Engine-level scenarios: run Ollama under graphsignal-run (or bare), send it
# requests, and report throughput, whether it survived, and what /signals held.
#
# Usage (on the GPU machine, with `ollama` and `graphsignal-run` on PATH):
#   bash scripts/scenarios/ollama_scenarios.sh <scenario>...
#   CONCURRENCY=8 bash scripts/scenarios/ollama_scenarios.sh baseline prof
#
# Scenarios:
#   baseline        Ollama alone — the number everything else is compared to
#   prof            graphsignal-run, default modes
#   prof_node       graphsignal-run --cuda-graph-trace node (kernels inside graphs)
#   two_models      graphsignal-run; MODEL and MODEL2 loaded and busy at once
#   load_cycles     graphsignal-run; load and unload MODEL CYCLES times, then
#                   count failures and leftover /dev/shm directories. GPU
#                   and token data stay near 0: the process ends with the
#                   request, before its last second or two is written
#   runner_death    graphsignal-run; SIGSEGV the model's process during a
#                   request, then send another: one error, and it recovers
#   partial_offload graphsignal-run; MODEL with GPU_LAYERS layers on the GPU
#   oom             graphsignal-run; ask for more GPU memory than there is.
#                   Refused where the GPU shares the system's memory (DGX
#                   Spark, Jetson): there it takes the whole machine down
#   graceful_stop   graphsignal-run; SIGTERM the server during a request
#
# Environment:
#   MODEL, MODEL2  models (default llama3.2:3b, llama3.2:1b); pulled if missing
#   OLLAMA_PORT    Ollama's port here (default 21434, not the usual 11434)
#   SIGNALS_PORT   the profiler's /signals port (default 18259)
#   OUT_DIR        logs and payloads (default /tmp/ollama_scenarios)
#   DATA_DIR       HOME and model store for these runs (default $OUT_DIR/data),
#                  so an installed Ollama's models and keys are not touched
#   CONCURRENCY    parallel requests, and Ollama's slots per model (default 4)
#   REQUESTS       requests per measurement (default 24)
#   NUM_PREDICT    tokens per request (default 512)
#   CONTEXT_LENGTH context per slot (default 4096). Ollama's own default grows
#                  with GPU memory and is multiplied by the slots: tens of GB
#   CYCLES         load_cycles: how many (default 20)
#   GPU_LAYERS     partial_offload: layers on the GPU (default 10)
#   GS_DEBUG       GRAPHSIGNAL_DEBUG for profiled runs (default 0)
#   GS_FLAGS       extra graphsignal-run flags for prof

set -u
# A test run must not ask api.graphsignal.com for the latest release.
export GRAPHSIGNAL_DISABLE_VERSION_CHECK=1

MODEL=${MODEL:-llama3.2:3b}
MODEL2=${MODEL2:-llama3.2:1b}
OLLAMA_PORT=${OLLAMA_PORT:-21434}
SIGNALS_PORT=${SIGNALS_PORT:-18259}
OUT_DIR=${OUT_DIR:-/tmp/ollama_scenarios}
DATA_DIR=${DATA_DIR:-$OUT_DIR/data}
CONCURRENCY=${CONCURRENCY:-4}
REQUESTS=${REQUESTS:-24}
NUM_PREDICT=${NUM_PREDICT:-512}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-4096}
CYCLES=${CYCLES:-20}
GPU_LAYERS=${GPU_LAYERS:-10}
GS_DEBUG=${GS_DEBUG:-0}
GS_FLAGS=${GS_FLAGS:-}

mkdir -p "$OUT_DIR" "$DATA_DIR/models"
export HOME=$DATA_DIR OLLAMA_MODELS=$DATA_DIR/models OLLAMA_HOST=127.0.0.1:$OLLAMA_PORT
export OLLAMA_NUM_PARALLEL=$CONCURRENCY OLLAMA_NO_CLOUD=1
export OLLAMA_CONTEXT_LENGTH=$CONTEXT_LENGTH
export GRAPHSIGNAL_LISTEN_PORT=$SIGNALS_PORT GRAPHSIGNAL_DEBUG=$GS_DEBUG
export MODEL OUT_DIR
URL=http://$OLLAMA_HOST
SERVER=

# --------------------------------------------------------------- processes
# Everything is found from the pid this script started, never by name: another
# Ollama may be running on the machine.

descendants() {
  local child
  for child in $(pgrep -P "$1"); do echo "$child"; descendants "$child"; done
}

# The models' processes, without zombies (a container's PID 1 may not reap).
runners() {
  local pid
  for pid in $(descendants "$SERVER"); do
    [ "$(cat "/proc/$pid/comm" 2>/dev/null)" = llama-server ] \
      && ! grep -q '^State:.*Z' "/proc/$pid/status" 2>/dev/null && echo "$pid"
  done
}

up() { curl -sf -m 5 "$URL/api/version" >/dev/null; }

start() {
  local name=$1 i; shift
  if up; then echo "$name: something already serves $OLLAMA_HOST; set OLLAMA_PORT"; return 1; fi
  echo "=== $name: $*"
  "$@" > "$OUT_DIR/server_$name.log" 2>&1 < /dev/null &
  SERVER=$!
  for i in $(seq 1 120); do
    up && return 0
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 0.5
  done
  echo "$name: server failed to start (see $OUT_DIR/server_$name.log)"
  tail -5 "$OUT_DIR/server_$name.log"
  stop
  return 1
}

stop() {
  [ -n "$SERVER" ] || return 0
  kill -TERM "$SERVER" 2>/dev/null
  wait "$SERVER"
  echo "  server exit status $?"
  SERVER=
}
trap 'stop >/dev/null' EXIT

signals() { curl -s -m 5 "http://127.0.0.1:$SIGNALS_PORT/signals" > "$OUT_DIR/signals_$1.json"; }

# --------------------------------------------------------------- load

pull() {
  local model
  for model in "$@"; do
    curl -sf "$URL/api/show" -d "{\"model\":\"$model\"}" >/dev/null && continue
    echo "  pulling $model"
    curl -s "$URL/api/pull" -d "{\"model\":\"$model\",\"stream\":false}"; echo
  done
}

# load <model> <requests> [extra options as JSON members]: prints tokens/s over
# the wall clock, which counts all slots, and failures.
load() {
  python3 - "$URL" "$1" "$2" "$CONCURRENCY" "$NUM_PREDICT" "${3:-}" <<'EOF'
import concurrent.futures as cf, json, sys, time, urllib.request
url, model, requests, concurrency, num_predict, extra = sys.argv[1:]
options = {"num_predict": int(num_predict), "temperature": 0, **json.loads("{%s}" % extra)}

def one(i):
    # The prompts differ from the first word, so no request reuses a prefix.
    body = {"model": model, "stream": False, "options": {**options, "seed": i},
            "prompt": f"{i}. Write a long story about a lighthouse."}
    try:
        with urllib.request.urlopen(url + "/api/generate", json.dumps(body).encode(), timeout=900) as r:
            return json.load(r)["eval_count"], None
    except Exception as e:
        detail = e.read().decode(errors="replace") if hasattr(e, "read") else ""
        return 0, f"{e} {detail}".strip()[:200]

start = time.time()
with cf.ThreadPoolExecutor(int(concurrency)) as pool:
    results = list(pool.map(one, range(int(requests))))
seconds = time.time() - start
errors = [e for _, e in results if e]
tokens = sum(t for t, _ in results)
print(f"  {model}: {len(results) - len(errors)} ok, {len(errors)} failed, "
      f"{tokens} tokens, {tokens / seconds:.1f} tok/s")
for e in sorted(set(errors))[:3]:
    print("    " + e)
EOF
}

# summary <scenario>: what the saved payload says.
summary() {
  python3 - "$OUT_DIR/signals_$1.json" <<'EOF'
import json, sys
try:
    payload = json.load(open(sys.argv[1]))
except Exception as e:
    sys.exit(f"  no /signals payload: {e}")
metrics = payload["metrics"]

def each(name):
    for m in metrics:
        if m["name"] == name:
            yield m["tags"], m["stats"]

def total(name):
    return sum(s.get("total") or 0 for _, s in each(name))

def by(name, tag, field="total"):
    out = {}
    for tags, stats in each(name):
        out[tags.get(tag)] = out.get(tags.get(tag), 0) + (stats.get(field) or 0)
    return out

print(f"  gpu busy {total('cuda_device_busy_nanoseconds') / 1e9:.2f}s")
for name in ("cuda_graphs_nanoseconds", "cuda_kernels_nanoseconds"):
    frames = [f for _, s in each(name) for f in s["frames"]]
    print(f"  {name}: {sum(f['value'] for f in frames) / 1e9:.2f}s, "
          f"{sum(f['samples'] for f in frames)} samples, {len(frames)} frames")
steps, tokens = by("ollama:slot_steps", "model_name"), by("llamacpp:tokens_predicted", "model_name")
size, vram = (by(n, "model_name", "value") for n in ("ollama:model_size_bytes", "ollama:model_vram_bytes"))
for model in sorted(set(steps) | set(size)):
    share = f"{100 * vram.get(model, 0) / size[model]:.0f}%" if size.get(model) else "unloaded"
    print(f"  {model}: slot_steps {steps.get(model, 0):.0f}, tokens_predicted "
          f"{tokens.get(model, 0):.0f}, on gpu {share}")
for tags, stats in each("ollama:http_requests"):
    print(f"  {tags['path']} {tags['status']}: {stats['total']}")
for tags, stats in each("ollama:request_duration_seconds"):
    print(f"  {tags['path']} duration p50 {stats['p50']}s p95 {stats['p95']}s")
print("  workload_errors: " + ", ".join(f"{k}={v}" for k, v in sorted(by("workload_errors", "class").items())))
for e in payload["errors"][-5:]:
    print("  error:", e["message"][:200])
EOF
}

settle() { sleep 4; }   # an error entry closes 1 s after its first line

# --------------------------------------------------------------- scenarios

measured() {
  local name=$1; shift
  start "$name" "$@" || return
  pull "$MODEL"
  load "$MODEL" "$CONCURRENCY" > /dev/null   # loads the model, warms up
  load "$MODEL" "$REQUESTS"
  if [ "$name" != baseline ]; then settle; signals "$name"; summary "$name"; fi
  stop
}

two_models() {
  OLLAMA_MAX_LOADED_MODELS=2 start two_models graphsignal-run ollama serve || return
  pull "$MODEL" "$MODEL2"
  load "$MODEL" "$REQUESTS" & local a=$!
  load "$MODEL2" "$REQUESTS" & local b=$!
  sleep 15
  graphsignal-top --once --port "$SIGNALS_PORT" | sed -n '/ENGINE/,/^ *$/p'
  wait $a $b
  settle; signals two_models; summary two_models
  stop
}

load_cycles() {
  start load_cycles graphsignal-run ollama serve || return
  pull "$MODEL"
  local i failed=0
  for i in $(seq 1 "$CYCLES"); do
    curl -sf -m 300 "$URL/api/generate" -o /dev/null \
      -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false,\"keep_alive\":0,\"options\":{\"num_predict\":5}}" \
      || failed=$((failed + 1))
    sleep 1
  done
  echo "  $CYCLES cycles, $failed failed, /dev/shm directories: $(ls -d /dev/shm/graphsignal_* 2>/dev/null | wc -l)"
  settle; signals load_cycles; summary load_cycles
  sleep 125   # dead processes' directories go after 60 s without writes
  echo "  two minutes later: $(ls -d /dev/shm/graphsignal_* 2>/dev/null | wc -l) directories"
  stop
}

runner_death() {
  start runner_death graphsignal-run ollama serve || return
  pull "$MODEL"
  load "$MODEL" 1 > /dev/null
  CONCURRENCY=1 NUM_PREDICT=4000 load "$MODEL" 1 & local request=$!
  sleep 5
  local pid; pid=$(runners | head -1)
  echo "  SIGSEGV to runner ${pid:-none}"
  [ -n "$pid" ] && kill -SEGV "$pid"
  wait $request
  echo "  next request:"
  CONCURRENCY=1 load "$MODEL" 1
  settle; signals runner_death; summary runner_death
  stop
}

partial_offload() {
  start partial_offload graphsignal-run ollama serve || return
  pull "$MODEL"
  load "$MODEL" "$CONCURRENCY" "\"num_gpu\": $GPU_LAYERS"
  sleep 11   # /api/ps is read every 10 s
  signals partial_offload; summary partial_offload
  stop
}

oom() {
  # A GPU with memory of its own reports its size; one that shares the
  # system's reports "[N/A]" or, on Jetson, nothing.
  local total
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  if ! [[ "$total" =~ ^[0-9]+$ ]]; then
    echo "=== oom: refused, this GPU has no memory of its own (nvidia-smi: '${total}')"
    return
  fi
  OLLAMA_NUM_PARALLEL=20 start oom graphsignal-run ollama serve || return
  pull "$MODEL"
  CONCURRENCY=1 load "$MODEL" 1 '"num_ctx": 131072, "num_gpu": 99'
  settle; signals oom; summary oom
  stop
}

graceful_stop() {
  start graceful_stop graphsignal-run ollama serve || return
  pull "$MODEL"
  load "$MODEL" 1 > /dev/null
  CONCURRENCY=1 NUM_PREDICT=4000 load "$MODEL" 1 > /dev/null & local request=$!
  sleep 4
  local pids t0; pids="$(descendants "$SERVER")"; t0=$SECONDS
  stop
  echo "  stopped in $((SECONDS - t0))s"
  wait $request
  sleep 5   # the watcher stays for one last update
  local pid
  for pid in $pids; do
    [ -d "/proc/$pid" ] && ! grep -q '^State:.*Z' "/proc/$pid/status" 2>/dev/null \
      && echo "  still running: $pid $(cat "/proc/$pid/comm")"
  done
}

for name in "$@"; do
  case "$name" in
    baseline)        measured baseline ollama serve ;;
    prof)            measured prof graphsignal-run $GS_FLAGS ollama serve ;;
    prof_node)       measured prof_node graphsignal-run --cuda-graph-trace node ollama serve ;;
    two_models|load_cycles|runner_death|partial_offload|oom|graceful_stop) $name ;;
    *) echo "unknown scenario: $name (baseline|prof|prof_node|two_models|load_cycles|runner_death|partial_offload|oom|graceful_stop)" ;;
  esac
done
echo "=== done: $*"
