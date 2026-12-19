<img src="assets/logo-text-theme.svg" alt="Graphsignal" width="300">

---

Graphsignal is a GPU profiler for AI agents to autonomously optimize inference performance across models, engines, and GPUs. It observes an inference engine or any GPU application from a sidecar process and exposes everything it measures through a local JSON API — everything an agent needs to profile, change flags or code, and measure again.

* GPU activity profiles via CUPTI/ROCm injection: cumulative time per kernel, per CUDA graph, and per memcpy/memset/synchronization kind, plus transfer byte counters.
* GPU probes: a vendorable C++ header to instrument code and kernels — by hand, or by an agent.
* GPU telemetry via NVML (NVIDIA) and AMD SMI (ROCm): utilization, memory, power, temperature, clocks, throttling, NVLink/PCIe throughput, XID and ECC errors.
* Process and host metrics: CPU time per thread (which thread is the bottleneck, and whether it waited for a core), context switches, page faults, cgroup CPU throttling, memory, command lines, runtimes.
* Inference engine metrics imported from Prometheus endpoints (vLLM, SGLang, TensorRT-LLM, Ollama, llama.cpp).
* Error capture from engine console output, including crashes and tracebacks.
* Local `/signals` HTTP endpoint serving metric statistics, recent errors, and resources as JSON, and `/metrics` serving the metrics in Prometheus format.

The profiler runs entirely locally: it listens on `127.0.0.1` (unless you bind it elsewhere with `--listen-host`) and sends no profiling data anywhere else unless you opt into the [production feedback loop](#production-feedback-loop).


## Installation

The default way to start is to give the profiler's skill to an AI agent — the skill is self-contained, so the agent installs the profiler, runs the workload under it, and reads the results itself:

```bash
# Claude Code
mkdir -p ~/.claude/skills/graphsignal && curl -fsSL \
  https://raw.githubusercontent.com/graphsignal/graphsignal/main/SKILL.md \
  -o ~/.claude/skills/graphsignal/SKILL.md
```

Other agents can be pointed at [SKILL.md](SKILL.md) directly.

Then ask for the outcome you want — "use graphsignal to optimize the latency of this vLLM server" — and the agent runs the loop: benchmark, profile, read the signals, change flags or code, measure again.

To install by hand:

```bash
UV_TOOL_BIN_DIR=/usr/local/bin uv tool install 'graphsignal[cu12]'   # CUDA 12.x
# or
UV_TOOL_BIN_DIR=/usr/local/bin uv tool install 'graphsignal[cu13]'   # CUDA 13.x
```

Or with pip:

```bash
pip install 'graphsignal[cu12]'
```

The `cu12`/`cu13` extras are Linux-only and only needed for GPU profiling.

Then wrap your launch command with `graphsignal-run`:

```bash
graphsignal-run vllm serve <model> --port 8001
```

Works with any command:

```bash
graphsignal-run sglang serve --model-path <model> --port 8000
graphsignal-run trtllm-serve <model> --port 8000
graphsignal-run ollama serve
graphsignal-run python my_app.py
```

Options (before the command):

| Flag | Purpose |
| --- | --- |
| `--version` | Print the profiler version and exit. |
| `--metrics-port PORT` | Port to scrape the engine's Prometheus metrics on (default: derived from the engine's `--port`). |
| `--listen-host HOST` | Host to bind the `/signals` and `/metrics` endpoint to (default: `127.0.0.1`). Set e.g. `0.0.0.0` to expose it for remote access — anything on that network can then read it. Set `GRAPHSIGNAL_LISTEN_TOKEN` in the environment of `graphsignal-run` to require `Authorization: Bearer <token>` on `/signals` and `/metrics` (`401` without it; `/health` stays open); `graphsignal-top` reads the same variable. The endpoint is plain HTTP, so the token is not encrypted in transit. |
| `--listen-port PORT` | Port for the `/signals` and `/metrics` endpoint (default: `18259`). If the port is busy, `graphsignal-run` exits with an error instead of starting the workload. |
| `--cuda-graph-trace {graph\|node}` | Granularity for CUDA graph launches (default: `graph`). `graph` times each replay as a whole into `cuda_graphs_nanoseconds`; `node` times the kernels inside the graph individually into `cuda_kernels_nanoseconds`. Also settable via `GRAPHSIGNAL_CUDA_GRAPH_TRACE`; the flag wins. |
| `--dcgm-exporter URL` | Full URL of a node-local NVIDIA dcgm-exporter metrics endpoint (e.g. `http://<node-ip>:9400/metrics`). Imports its `DCGM_FI_PROF_*` profiling metrics (SM, tensor-pipe and DRAM activity, PCIe and NVLink rates) for this workload's GPUs. Off unless given; the profiler never looks for an exporter on its own. Use the exporter on the workload's own node, not a cluster Service, which can route to another node's exporter. |
| `--rocm-kernel-trace {none\|all}` | Per-kernel tracing on ROCm (default: `none`). `all` times every kernel dispatch into `rocm_kernels_nanoseconds`. rocprofiler-sdk charges tens of microseconds per dispatch for it, so this is an investigation mode, not for production (see [Overhead](#overhead)). Also settable via `GRAPHSIGNAL_ROCM_KERNEL_TRACE`; the flag wins. |

Engine notes: the SGLang launcher adds `--enable-metrics` so the Prometheus endpoint is available; the vLLM launcher removes `--disable-log-stats` for the same reason; for Ollama and llama.cpp's server (`llama-server` or `llama serve`) the environment variable `LLAMA_ARG_ENDPOINT_METRICS=1` does it. Everything else on the command line is passed through unchanged.

For Ollama, profile the server (`ollama serve`), not `ollama run`, which is only a client. Each loaded model runs in a process of its own, so engine metrics carry `model_name`. Ollama ships its own CUDA runtime: install `cu12` when `nvidia-smi` shows a CUDA version below 13 or a GPU is older than Turing, `cu13` otherwise. Ollama reports no time to first token, inter-token latency or KV-cache usage. See the [Ollama guide](https://graphsignal.com/docs/integrations/ollama/) for running it as a systemd service or in Docker, and the [llama.cpp guide](https://graphsignal.com/docs/integrations/llamacpp/) for `llama-server` on its own.

For these engines the profiler also probes the engine's health endpoint every 5 seconds on its serving port, and reports startup, uptime and downtime. It uses an endpoint that does no inference: `/health` on vLLM, TensorRT-LLM and `llama-server`, `/api/version` on Ollama, and `/ready` on SGLang, whose `/health` runs a one-token generation by default. SGLang releases without `/ready` (0.5.10 and earlier) get `/ping` instead, which only shows that the HTTP server is up. On vLLM each probe writes one access-log line; add `--disable-access-log-for-endpoints /health` to the vLLM command to silence them.


## Optimization loop

While the workload runs, the profiler serves everything it measures at:

```bash
curl -s http://127.0.0.1:18259/signals
```

The response contains:

* `context` — run and host identity tags.
* `metrics` — every metric as its latest snapshot: gauges report the current value; counters report cumulative totals; histograms report exact `count/sum/min/max` plus `mean` and `p50/p95` estimated from their bins; profiles report per-frame cumulative values (e.g. time per kernel), sorted descending.
* `errors` — the most recent warnings and errors, including exceptions extracted from engine console output.
* `resources` — hosts, processes (with command lines), and GPU devices.

`null` means not measured; `0` means measured zero. The endpoint lives as long as the profiled workload.

The endpoint is what closes the loop: an AI agent launches the workload under `graphsignal-run`, polls `/signals` under load, reads which kernels, transfers, or synchronization dominate, changes flags or code, and measures again. [SKILL.md](SKILL.md) teaches an agent the payload semantics and how to interpret it; see the [AI Optimization guide](https://graphsignal.com/docs/guides/ai-optimization/) for the full workflow.

Engines that capture their decode step into a CUDA graph — vLLM, SGLang, TensorRT-LLM, Ollama, llama.cpp — replay one graph per token, so by default their decode time arrives as whole replays in `cuda_graphs_nanoseconds` and `cuda_kernels_nanoseconds` holds only the eager (prefill) kernels. When the loop needs a per-kernel ranking, relaunch with `--cuda-graph-trace node`: the same kernels then appear in `cuda_kernels_nanoseconds` by symbol, `cuda_graphs_nanoseconds` goes empty, and the `cuda_graph_trace_mode` gauge records which granularity produced the payload. It needs no elevated privileges — it is an investigation mode, not a deployment default (see Overhead).

## Prometheus metrics

The same listener serves the metrics in the Prometheus text format, so a Prometheus server can scrape them into an existing Grafana stack:

```bash
curl -s http://127.0.0.1:18259/metrics
```

* Gauges stay gauges; counters get a `_total` suffix.
* Histograms become Prometheus histograms (`_bucket{le}`, `_count`, `_sum`), plus `_min`/`_max` gauges where the source keeps the extremes.
* Profiles become two counters with one series per frame: `<name>_total` (cumulative value) and `<name>_samples_total` (sample count). Kernel frames carry `kernel`, `symbol`, `category`, and `library` labels.

Metric tags and the run's context tags become labels (`process.pid` → `process_pid`); the version and instance id are on the `graphsignal_profiler_info` gauge. A kernel leaderboard in Grafana:

```text
topk(20, rate(cuda_kernels_nanoseconds_total[1m]))
```

See the [Prometheus Metrics guide](https://graphsignal.com/docs/reference/prometheus-metrics/) for the scrape config, label rules, and caveats.

## Live view

`graphsignal-top` is the same endpoint for people: a `top`-like terminal view of the workload, refreshed every second.

```bash
graphsignal-top
```

<img src="assets/graphsignal-top.png" alt="graphsignal-top: GPU utilization and memory, engine throughput and latency, GPU time breakdown, and kernels ranked by time for Qwen3-32B on two RTX PRO 6000s under SGLang" width="100%">

Per GPU: utilization over time, memory, power, temperature, clocks, PCIe traffic, XID errors and throttling, all from the NVML (or AMD SMI) telemetry. The engine block comes from the scraped Prometheus metrics: running and waiting requests, KV-cache usage, token throughput over time, and TTFT / TPOT / end-to-end latency quantiles. For Ollama it lists the loaded models, each with its share on the GPU and its token rate. Rates and the kernel ranking cover the last 5 seconds (`--window`). Kernels are named by a built-in taxonomy; the details view (`⏎`) shows the full mangled symbol, the totals since start, and the per-process split. `g`, `m` and `s` switch the table to CUDA graph replays, memory transfers and host synchronization; `t` shows the host side — every process's threads ranked by CPU time as a share of one core, so a scheduler loop pinned at 100% while the GPU idles is one keystroke away.

A workload on another machine is one flag away, provided its profiler was started with `--listen-host`:

```bash
graphsignal-top --host gpu-box --port 18259
```

`graphsignal-top --once` prints a single frame and exits — the same view for scripts, logs, and agents that would rather read a page than a JSON payload. Colors follow `NO_COLOR` and `--no-color`.

## GPU probes

Add probes to a library, application, or CUDA/HIP kernels — by hand, or by an AI agent instrumenting the code it is optimizing. Vendor the header (Apache-2.0, self-contained, no dependencies):

```bash
curl -fsSL https://raw.githubusercontent.com/graphsignal/graphsignal/main/include/graphsignal/probe.h -o third_party/graphsignal/probe.h --create-dirs
```

Register instruments and record values from host code:

```cpp
#include <graphsignal/probe.h>

static graphsignal_probe_entry* g_batch_ns;

void init() {
    g_batch_ns = graphsignal_probe_register(
        "myengine_batch_duration_nanoseconds", GRAPHSIGNAL_HISTOGRAM, NULL, NULL, 0);
}

void step() {
    uint64_t t0 = graphsignal_now_ns();
    // ... work ...
    graphsignal_record(g_batch_ns, graphsignal_now_ns() - t0);
}
```

Profile instruments aggregate cumulative counters per named frame (up to 250 frames), like time per operation:

```cpp
static graphsignal_probe_entry* g_ops;

void init() {
    g_ops = graphsignal_probe_register(
        "myengine_ops_nanoseconds", GRAPHSIGNAL_PROFILE, NULL, NULL, 0);
}

void run_op(const char* op_name) {
    uint64_t t0 = graphsignal_now_ns();
    // ... op ...
    graphsignal_profile_add_by_name(g_ops, op_name, graphsignal_now_ns() - t0);
}
```

Or from inside CUDA kernels, with `<graphsignal/probe_cuda.h>` (HIP: `<graphsignal/probe_rocm.h>`):

```cpp
#include <graphsignal/probe_cuda.h>

static graphsignal_probe_entry* g_tile_ns;

void init() {
    g_tile_ns = graphsignal_probe_register_cuda(
        "mykernels_tile_duration_nanoseconds", NULL, NULL, 0);
}

__global__ void my_kernel(..., graphsignal_instrument_data* tile_ns) {
    unsigned long long t0 = graphsignal_gtimer();
    // ... tile work ...
    if (threadIdx.x == 0) {
        GRAPHSIGNAL_RECORD(tile_ns, graphsignal_gtimer() - t0);
    }
}

// launch: my_kernel<<<...>>>(..., graphsignal_probe_device_data(g_tile_ns));
```

The record path is lock-free — a few relaxed 64-bit atomics — and probes are inert when nothing reads them. When the process runs under `graphsignal-run`, probe values appear in `/signals` automatically, alongside the built-in metrics.

See the [GPU Probes guide](https://graphsignal.com/docs/guides/gpu-probes/) for complete instrumentation instructions.


## Production feedback loop

Optionally, the profiler can upload its signals to Graphsignal, so production behavior feeds back into development: AI agents retrieve production metrics, errors, and resources from the server via the Signals API and use them to optimize the workload.

Enable it by setting an API key before launching:

```bash
export GRAPHSIGNAL_API_KEY=<api-key>
graphsignal-run vllm serve <model> --port 8001
```

Without the key, no profiling data is ever uploaded. With it, the profiler additionally uploads new signals once per second to `https://api.graphsignal.com/api/v1/ingest` (override the base with `GRAPHSIGNAL_API_BASE`). The local `/signals` endpoint works the same either way.

The optional `GRAPHSIGNAL_DEPLOYMENT_ID` variable says which deployment a run is part of, which keeps runs apart when several deployments report under one API key; it sets the `deployment.id` tag. A test or lab environment gets a Project and API key of its own. Give every instance of one deployment the same id and change it when the configuration changes. Without the variable, an engine run (vLLM, SGLang, TensorRT-LLM, Ollama, llama.cpp) gets a default id built from the engine, the model, its flags, its environment variables and its version, such as `vllm-qwen3-8b-3f9a2c1e`; an empty variable turns the default off.

Uploaded signals are read back with the same API key: `GET /api/v1/instances` lists the instances that have reported, and `GET /api/v1/signals?instance_id=<id>` returns an instance's signals snapshot in the same shape as the local `/signals` payload. See the [Signals API reference](https://graphsignal.com/docs/reference/signals-api/) for usage.


## Overhead

GPU activity is collected with low-overhead CUPTI/ROCm activity APIs inside the workload process; everything else — analysis, statistics, the HTTP endpoint — runs in the sidecar profiler process. Nothing here needs root or GPU profiling privileges.

Three collection modes, in the order you should reach for them:

* **Kernels** (default) — just `graphsignal-run`. Cheap enough to leave on, including in production. Overhead can be higher on small, launch-bound models.
* **Graph node trace** — `--cuda-graph-trace node`, when the default mode puts all the GPU time in `cuda_graphs_nanoseconds` and you need it per kernel. Run it for the investigation, then go back to the default.
* **ROCm kernel trace** — `--rocm-kernel-trace all`, the ROCm counterpart: by default the ROCm library collects transfers, synchronization, device telemetry and engine metrics but no per-kernel time, because rocprofiler-sdk intercepts the completion of every traced dispatch at tens of microseconds each, graph-replayed or not (measured ~50 µs on an MI300X VF, 6 → 27 ms per decode token on a small model). Switch it on to rank kernels, read the profile, switch it off. Not for production.
* **GPU probes** — instrument the code with [probe.h](include/graphsignal/probe.h), once a kernel is named and the question is which part of it. Safe to leave in production; cost follows how densely you record.

What each mode costs, measured, and the method behind the numbers: [Profiler Overhead guide](https://graphsignal.com/docs/guides/profiler-overhead/).

## Security and privacy

The profiler runs as a sidecar process and does not require root or elevated privileges. Its `/signals` and `/metrics` endpoint binds to `127.0.0.1` by default — when no listen host is specified, it is not reachable from outside the machine. Binding another host with `--listen-host` is an explicit opt-in that exposes the endpoint for remote access; it is read-only but unauthenticated, so restrict access at the network level, or set `GRAPHSIGNAL_LISTEN_TOKEN` to require `Authorization: Bearer <token>` on `/signals` and `/metrics` (`graphsignal-top` reads the same variable). The values of credential flags on profiled command lines (`--api-key`, `--hf-token`, `--password`, …) are replaced with `[redacted]`. `graphsignal-run` binds the listen address before it starts the workload and exits with an error, without launching it, when the port is taken.

Signals are uploaded only when `GRAPHSIGNAL_API_KEY` is set, and only to the server it reports to. Without the key, no profiling data ever leaves the machine. Remote commands are not possible in any configuration.

Content and sensitive information, such as prompts and completions, are not recorded.

Once per run the profiler asks `api.graphsignal.com` whether a newer release exists, sending its own version and nothing else; set `GRAPHSIGNAL_DISABLE_VERSION_CHECK=1` to turn it off.
