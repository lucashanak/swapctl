# swapctl

swapctl is a self-hosted web UI that manages the full lifecycle of GGUF models for
[llama-swap](https://github.com/mostlygeek/llama-swap). Browse Hugging Face, pick a
quant, download it, auto-register it in `/etc/llama-swap/config.yaml`, run IQ
benchmarks, manage TTS voices, and transcribe audio — all from the browser.

## Architecture

```
Browser
  |
  v
swapctl :8090  (FastAPI + HTMX + Alpine.js)
  |
  +-- HF API (search, file list, download)
  +-- /etc/llama-swap/config.yaml  (ruamel round-trip edit)
  +-- systemctl restart llama-swap
  +-- /models/<model-id>/          (GGUF files on disk)
  +-- /models/voices/              (Piper ONNX voice files)
  |
  v
llama-swap :8080
  +-- llama.cpp backends (LLM, Whisper STT)
```

## Quickstart (deploy from dev machine)

```bash
# Sync app/ only (safe when remote has no internet — skips pip)
rsync -a app/ pve2-llm:/opt/swapctl/app/
ssh pve2-llm 'systemctl restart swapctl'

# Full deploy (installs venv + deps — requires internet on remote)
./deploy.sh
```

> **Note:** Do not run `deploy.sh` if the remote host has no internet access. Use the
> `rsync app/` pattern instead — it only ships Python source, which needs no pip step.

Override the SSH target with `--host`:

```bash
./deploy.sh --host my-gpu-box
```

## Local development

```bash
uv venv && source .venv/bin/activate
pip install -e '.[dev]'
uvicorn app.main:app --reload
```

The app is then available at `http://localhost:8090`.

## Features

### Model management
Browse Hugging Face, download GGUF files, auto-register in llama-swap config, run
removal and updates, view VRAM estimates.

### IQ benchmark
The IQ test (`test_type=iq3`) asks 117 generated questions in six categories, grades
them with a program and compares models question by question. It then plays 36 tool-use
tasks in simulated workplaces, scored on their own as **Agent** (`test_type=agent3` runs
only those). The IQ button asks a quick set of questions (`quick.json`
in the suite); **Finish** (`test_type=iq3full`) adds the rest and the agent tasks. A test that broke off goes on from its saved answers. **Night tests** (Options)
run whatever is missing while nobody uses the machine. Its questions, keys and
graders are not part of this repository: they are read from
`/var/lib/swapctl/suites/iq3` (`SWAPCTL_IQ3_DIR`), and grading needs `bubblewrap`.
Without them swapctl falls back to the older test below.

**Virtual model "auto"** (Options, service `swapctl-auto`, port 8085): apps ask for the model `auto` and get
the first of up to three chosen models whose cards are free. A card is taken while a manual test runs on it,
while another busy model computes on it, or while somebody holds the GPU lock (`SWAPCTL_SPEED_GPU_LOCK`). The
lock holder may write `<igpu|dgpu|both|none> <pid> <name>` to `/run/gpu-window`; without it both cards count as taken.
The virtual model **`pool`** (own section in Options, also selectable as a step of `auto`) spreads several agents over two cards: each conversation (Claude Code session id, else its The computed times start from the speed test and are corrected by how long real answers take, per card and number of agents.
first message) keeps its card and cache and moves only when the other card is clearly faster or its own is taken.
The answer names the real model. `auto` returns to a better model only after a pause.

The older test (`test_type=intelligence`) ships with swapctl and stays available for
byte-identity checks between builds (button **IQ=**). It has configurable categories
(math, reasoning, code, Czech, …). Thinking mode is auto-detected per model (no manual flag needed).
Results include per-question token counts and total duration for effectivity ranking
(IQ × 0.7 + speed × 0.3).

### Speed test
A queued job (button **Spd** / **Spd+** on the Models page, or
`POST /api/test/run/{model_id}` with `test_type=speed` and `preset=quick|full`)
that measures a model over HTTP through llama-swap, the way it is served:

| row | quick (~2-5 min) | full |
|---|---|---|
| C1 decode, 3 code and 3 prose prompts, 256 tokens each | yes | yes |
| agent step: 1K new tokens on a 30K conversation, 128 tokens out | x4 | x4 |
| prefill wall time, 8 output tokens | 31K | 8K / 31K / 43K / 175K x2 |
| short-request TTFT while a 43K prompt prefills | | x2 |
| C4 / C8 aggregate decode, aggregate wall, median TTFT | C8 x2 | C4 + C8 x3 |
| memory of the model's processes, energy per token, clock and power per card | yes | yes |

Requests are greedy with thinking off; a model that thinks anyway is measured on
its thinking and marked so. The C1 prompts are identical in every run, because
the text decides how many draft tokens are accepted; an answer shorter than 200
tokens is dropped and a spare prompt replaces it. Every other request starts with
a unique nonce so no prefix cache is reused, and a warm-up plus one uncounted 31K
prefill run first. The agent step uses a 16K conversation when 30K does not fit;
the result names the depth. With fewer sessions than streams, the time to first
token is also shown apart for the served and the queued requests. A prompt that
does not fit the model's per-request context (gufo `--context` is per session,
llama-server `-c` is shared by its slots) is skipped and listed as skipped.

This is version 2 of the method. Results of version 1 stay in the history, are
marked "old test" and are measured again by the night tests. A result shows its
difference from the previous run of the same method, preset and prompts when it
is larger than the usual noise.

Each run is stored on the model's registry record (`speed_history`, last 20)
with the engine binary sha256, the cmd sha256 and the prompt-set hash, so two
runs are comparable only when those match; the raw per-request records and the
sensor series go to a run file. `GET /api/test/speed/{model_id}` returns the
runs.

Prompts are generated deterministically unless `SWAPCTL_SPEED_PROMPT_DIRS`
points at directories with `<case>.txt` files (`code_5k`, `prose_4k`,
`code_8k`, `prose_31k`, `code_43k`, `code_175k`, `cc_code_0..3`,
`cc_prose_0..3`; an optional `manifest.json` maps case to token count).

When other tooling shares the GPU, set `SWAPCTL_SPEED_GPU_LOCK` and
`SWAPCTL_SPEED_BUILD_LOCK` to its flock(1) files: a run waits (up to
`SWAPCTL_SPEED_LOCK_TIMEOUT` seconds) until it can hold the GPU lock exclusively
and the build lock shared, and keeps both for the whole run.

### Backend registry / per-model backend switching
Each model can be assigned a specific llama-swap backend (e.g. `llama-cpp-vulkan`,
`llama-cpp-rocm`, `whisper-server`). The registry performs an architecture
compatibility check before writing the config — mismatched backends are rejected with
a clear error. Speculative decoding draft pairings are configured separately per
model in the UI.

### Audio — TTS (Piper)
`POST /api/v1/audio/speech` synthesizes text to WAV. Voices are loaded in-process via
the `piper-tts` ONNX package on first use (~3 s) and cached in RAM for subsequent
calls (~0.3 s). RAM cost: ~150 MB per medium-quality voice. Manage voices at
`/manage/voices` or via the install/uninstall API endpoints.

### Audio — STT (Whisper)
`POST /api/v1/audio/transcriptions` transcribes audio via a llama-swap
whisper-server backend. Compatible with the OpenAI `/v1/audio/transcriptions` shape.

### Voice manager page
`/manage/voices` lists installed voices, shows the full Piper catalog, and lets you
install or remove voices with one click. Includes an in-browser preview player.

### API reference page
`/manage/api-docs` documents all public and management endpoints with copy-pastable
`curl` examples. See it for full endpoint details.

## Configuration

swapctl is configured through environment variables (or `/etc/swapctl.env`):

| Variable | Default | Description |
|---|---|---|
| `SWAPCTL_MODELS_DIR` | `/models` | Directory where GGUF files are stored |
| `SWAPCTL_CONFIG_PATH` | `/etc/llama-swap/config.yaml` | llama-swap config file |
| `SWAPCTL_REGISTRY_PATH` | `/var/lib/swapctl/registry.json` | swapctl state file |
| `SWAPCTL_SERVICE` | `llama-swap` | systemd service name to restart |
| `SWAPCTL_ENDPOINT` | `http://127.0.0.1:8080` | llama-swap API base URL |
| `SWAPCTL_PORT_BASE` | `9100` | Starting port for new llama-swap model blocks |
| `SWAPCTL_CTX_DEFAULT` | `65536` | Default context window size |
| `SWAPCTL_BIND_HOST` | `0.0.0.0` | Host uvicorn binds to |
| `SWAPCTL_BIND_PORT` | `8090` | Port uvicorn binds to |
| `SWAPCTL_ZFS_REWRITE_HOST` | *(empty, off)* | ssh target that can run `zfs` on the models dataset, e.g. `root@zfs-host` |
| `SWAPCTL_ZFS_DATASET` | *(empty, off)* | ZFS dataset mounted at `SWAPCTL_MODELS_DIR` |
| `SWAPCTL_ZFS_SMALL_RECORDSIZE` | `16K` | Record size for files read row by row at decode time |
| `SWAPCTL_TEST_SHARE_MAX_GB` | `70` | IQ tests run on both graphics cards at once; an integrated-GPU model above this size does not load beside a discrete-card test |
| `SWAPCTL_SPEED_GPU_LOCK` | *(empty, off)* | flock file the speed test holds exclusively while it runs |
| `SWAPCTL_SPEED_BUILD_LOCK` | *(empty, off)* | flock file the speed test holds shared while it runs |
| `SWAPCTL_SPEED_LOCK_TIMEOUT` | `14400` | Seconds a speed test waits for those locks before failing |
| `SWAPCTL_SPEED_PROMPT_DIRS` | *(empty, built-in)* | Colon-separated directories with speed-test prompt files |

### Small ZFS records after download

Some runtimes read one tensor row by row from disk while decoding (the per-layer
token embedding table of the qwen4exp family: Qwen3.8-Flash-Next, Qwen4). On a
dataset with large records every 4 KiB row read pulls a whole record, which cut
MTP decode from 81 to 72 tok/s on Qwen4-35B and roughly halved it on Flash-Next.
With the two `SWAPCTL_ZFS_*` variables set, an install rewrites only the shards
holding such a tensor into small records (dd while the dataset's recordsize is
temporarily small, verified with cmp; `cp` would keep the old blocks through ZFS
block cloning). Other models and shards keep the dataset's large records, which
suit whole-weight loads. For an already installed model, stop it and run
`.venv/bin/python -m app.zfs_records <model_dir>`.

## Security model

swapctl runs **as root** inside its LXC (it edits `/etc/llama-swap/config.yaml` and
calls `systemctl restart llama-swap`). The UI requires a session cookie (login page at
`/manage/login`). Audio API endpoints (`/api/v1/audio/*`) are public — no auth
required, by design, for OpenWebUI and external integrator compatibility.

HTML responses carry `Cache-Control: no-store` headers so browsers never serve a
stale management page.

Mutating routes validate `model_id` / `repo_id` / `filename` with strict regexes and
`Path.resolve()` / `is_relative_to` checks to prevent path traversal.

**Before exposing beyond the LAN**, add at minimum a reverse proxy with HTTPS and
consider HTTP basic auth or OIDC for the management routes.

Known limitations:
- No per-IP rate limiting on install/update endpoints
- CDN-hosted Tailwind/HTMX/Alpine.js without SRI hashes

## Troubleshooting

**View service logs:**

```bash
journalctl -u swapctl -f
```

**Reset the registry** (does not touch config.yaml or model files):

```bash
rm /var/lib/swapctl/registry.json
systemctl restart swapctl
```

**Inspect the llama-swap config manually:**

```bash
cat /etc/llama-swap/config.yaml
systemctl status llama-swap
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool
```

**Service fails to start:**

Check that `/opt/swapctl/.venv/bin/python` exists. If not, re-run `./deploy.sh`.
Ensure `/var/lib/swapctl/` exists and is writable by root:

```bash
ls -ld /var/lib/swapctl/
```
