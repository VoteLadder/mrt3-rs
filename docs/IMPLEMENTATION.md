# Implementation guide

This document describes what the code in this repository actually does, how to
build and run it, what the web control surface exposes, and which measurements
have been taken. Numbers are copied from `BENCHMARKS.md` or were re-measured on
2026-12-13 as noted; nothing here is estimated. Where the repository disagrees
with itself the disagreement is called out instead of resolved by guesswork.

`README.md` is the quick start and `docs/RUNTIME.md` is the one-page operator
card shipped inside the package. This file is the long form.

## 1. Scope and vocabulary

* **Reference engine** — `engines/reference`. Full-precision weights, standard
  top-k sorting, no kernel reordering. It is the correctness target, not a
  real-time target. Measured RTF 1.7823 on the A4000, i.e. slower than real
  time.
* **Hybrid engine** — `engines/hybrid`, the default. `BENCHMARKS.md` describes
  it as compact BF16 large transformer matrices, reordered kernels and FP16
  encoder convolutions; §4 records how the shipped directory is composed and
  where that description and the export flags disagree. Measured RTF 0.9260.
  It is **not bit-equivalent** to JAX output; see §8.
* **Paced / loopback run** — `--loopback file.wav`. The same queues, gate,
  prompts and statistics as live mode are driven by a WAV clock on a thread, so
  no microphone or speakers are opened. Useful for timing; it is not a physical
  audio-interface test.
* **Live run** — `--live`. Opens CPAL input and output devices. This is the only
  mode that exercises real hardware, and no microphone-to-ear latency
  measurement has been recorded for it.

The model is Google DeepMind Magenta RealTime 3 (`mrt3_base`). This is an
unofficial port: Rust owns audio, scheduling and prompt changes; LiteRT runs
MusicCoCa on the CPU; XLA/PJRT runs SpectroStream and the depth transformer on
CUDA. The native audio/inference process does not use Python; the optional web control server uses Python.

## 2. Repository map

| Path | Contents |
|---|---|
| `crates/mrt3-audio` | 48 kHz constants, `FrameAssembler`, CPAL duplex streams, lock-free queues, playback offset and counters |
| `crates/mrt3-engine` | Safe Rust wrapper over a small C ABI; `native/runner.cpp` drives PJRT, `native/style.cpp` drives LiteRT |
| `crates/mrt3-pipeline` | Role table, SentencePiece prompt encoding, MusicCoCa call, conditioning vector, per-frame encode/generate |
| `crates/mrt3-cli` | `mrt3` binary: argument parsing, offline/loopback/live drivers, input gate, statistics, trace CSV, recording |
| `export/` | JAX reference harness, engine exporter, parity/soak/PipeWire checks, packaging |
| `web/` | Stdlib-only HTTP control surface (`server.py`, `home.py`), UI (`index.html`, `app.js`, `style.css`), tests |
| `engines/` | Exported PJRT executables (gitignored). `hybrid/` is a symlink composite |
| `models/` | `checkpoints/mrt3_base.safetensors`, `resources/musiccoca/*.tflite`, `spm.model` (gitignored) |
| `dist/mrt3-linux-sm86/` | Self-contained 8.2 GB package: launcher, binary, CUDA/cuDNN/cuBLAS/cuFFT libraries, engines, MusicCoCa, notices |
| `tests/fixtures/` | `input_10s.wav` and the fixed-seed `golden/` arrays used by parity checks |
| `runs/`, `recordings/` | Gitignored outputs and saved band takes |

The source repository excludes model weights, compiled engines, recordings, and local runtime bundles.

## 3. Runtime data path

Audio is fixed at 48 kHz stereo. One model frame is 1,920 stereo sample pairs
(3,840 `f32` values) = 40 ms. Mono input is duplicated to both channels; no
resampling is performed anywhere.

```
input device ──cpal callback──> FrameAssembler ──ring(16 frames)──> inference thread
                                                                        │
                                        Pipeline::push(frame)           │
                                        ├─ Engine::encode  (PJRT "encode")
                                        ├─ dry = previous frame  (one-frame delay)
                                        ├─ cond[12..20] = codes + 7
                                        └─ Engine::generate (PJRT "generate")
                                                 │ 3,840 i16 PCM + 12 i16 codes
                                                 ▼
output device <──cpal callback── Playback <──ring(48,000 pairs)── mix(dry, wet, --dry-wet)
```

Details that matter when debugging:

* **One-frame delay.** `Pipeline::push` encodes the frame it was given, returns
  the *previous* frame as `dry`, and generates from the current frame's codes.
  Accompaniment is therefore one 40 ms frame behind the input before any
  buffering.
* **Rings.** Capture holds 16 frames (640 ms); a full ring increments
  `dropped_frames` rather than blocking the audio callback. Playback holds
  48,000 stereo pairs (one second). Starvation is counted once per contiguous
  gap (`underruns`), not per sample.
* **Priming and latency.** `Playback::render` starts only after
  `(240 + offset_ms) ms` of audio is queued, then applies the remaining
  sub-frame offset in sample pairs. The README quotes about 320 ms live
  buffering; the code's own prefill is 240 ms at `--offset-ms 0`, plus device
  and compute latency. No end-to-end figure has been measured.
* **Offset.** `--offset-ms` is clamped to −200…400 ms. Positive delays the
  band. Changes are applied by inserting or skipping stereo pairs, so ±5 ms
  steps are sample-accurate and do not cost a whole 40 ms block. The same
  clamp is enforced in the CLI and in `queues()`.
* **Conditioning vector.** 24 `int32` values: slots 0–11 MusicCoCa style codes,
  slots 12–19 the eight current audio codes, slot 20 the role, slots 21–23 the
  constants `18, 12, 29`. Codes are stored biased by +7; masked style levels
  become `6`. `engines/hybrid/condition.txt` (a symlink to `twelve/`) records a
  concrete example.
* **Roles.** `bass`, `drums`, `other`, `bass+drums`, `bass+other`,
  `drums+other`, `bass+drums+other` (`0..6`). `role` is `role_id + 7` in the
  conditioning vector; an unknown name is a startup error.
* **Prompt.** `spm.model` tokenises lower-cased text (≤127 pieces), padded to
  128; a fixed 768-float noise vector (`mapper-noise.f32`, compiled into the
  pipeline crate) is applied, and LiteRT returns a 768-float embedding plus 12
  codes. Only the first 6 codes are used; the rest are set to `-1` before the
  +7 bias. Prompt changes run on a worker thread with a 2-slot queue; a burst
  prints `prompt queue busy`.
* **Input gate.** The band starts after 3 of the last 5 frames are at or above
  the threshold, then stays open. While closed only the last 5 frames are
  retained and replayed on open, so the attack is not lost. Threshold defaults
  to −38 dBFS from `MRT3_GATE_DB`, clamped to −60…−20; invalid or non-finite
  values fall back to −38. `--check-mic` measures the input; the web UI uses those levels to suggest a threshold.
* **Recording.** `--record out.wav` writes the **wet (generated) signal only**,
  in a `.part` file, and hard-links it to the final name only if at least one
  frame was written. A 44-byte `.wav.part` is the normal residue of a session
  stopped before the first output frame.
* **Output files.** WAV renders are 16-bit PCM, 48 kHz, stereo. Files are
  created with `create_new`, so an existing path is an error rather than an
  overwrite. The offline path appends one zero frame to flush the final block
  and fails with `missing output` if the count does not match.

## 4. Exported engine format

Each engine directory contains `encode/` and `generate/`, and each of those
contains:

| File | Meaning |
|---|---|
| `pjrt.bin` | Serialized XLA executable unwrapped for `PJRT_Executable_DeserializeAndLoad` (`export/unwrap.py`) |
| `buffers.bin` | Concatenated row-major initial parameters and recurrent state |
| `layout.txt` | `MRT3X1 <params> <state> <in_bytes> <out_bytes>` then one line per tensor: `dtype nbytes rank dims…` |
| `shapes.json` | Same information as JSON plus parameter/state counts and dtypes |

`runner.cpp` validates the magic, tensor dtypes, ranks and byte counts, and the
executable's output count (`state + 1`). Expected sizes: encode input 15,360
bytes (1920×2 `f32`), encode output 32 bytes (8 `i32`); generate input 96 bytes
(24 `i32`), generate output 7,704 bytes (3,840 `i16` PCM + 12 `i16` codes).
State tensors are passed back into the next execution; the initial state is
marked non-donatable on the first step after `mrt_reset`, which is what makes a
reset reproducible.

The FFI surface is `mrt_new`, `mrt_free`, `mrt_reset`, `mrt_memory`,
`mrt_encode`, `mrt_generate`, `mrt_style`, `mrt_error`. One `Engine` owns one
GPU client; calls are synchronous. The CUDA plugin path comes from
`PJRT_PLUGIN`, and `runner.cpp` refuses to run with more than one addressable
device, which is why the launcher selects the A4000 by UUID.

Engine variants present on disk (from each `settings.json`):

| Directory | Flags | Size | Role |
|---|---|---|---|
| `reference` | `--full --standard-sort` | 9.0 G | correctness target; 541 `f32` tensors in `generate` |
| `bf16` | compact BF16, transposed | 4.7 G | earlier fast variant |
| `twelve` | `--transpose`, 12 output levels | 4.7 G | fast sampler/decoder |
| `four` / `six` | `--transpose --levels 4/6` | 4.7 G | reduced RVQ output widths |
| `mixed` | `--transpose --half-conv` | 4.7 G | FP16 convolutions in both graphs |
| `hybrid` | symlinks: `encode → ../mixed/encode`, `generate → ../twelve/generate` | — | default engine |

`engines/hybrid` has no `settings.json` of its own; it is exactly the two
symlink targets. Its `encode/pjrt.bin` and `generate/pjrt.bin` SHA-256 values
match the copies in `dist/mrt3-linux-sm86/engines/hybrid/`.

The tested hybrid uses the encoder from `mixed` and generator from `twelve`. A fresh `--half-encoder` export constructs an engine rather than the same symlink layout; performance and parity should be re-measured on the target system.

## 5. Build from a fresh clone

Prerequisites: Linux x86-64, RTX A4000 (16 GB) or equivalent, CUDA-12 driver,
Rust with edition 2024, C++17 compiler, `pkg-config`, ALSA headers, PipeWire
(for live audio), `uv`, Git, ~40 GB free disk. The repository ships no weights,
CUDA libraries or compiled GPU programs.

```bash
git clone https://github.com/VoteLadder/mrt3-rs.git
cd mrt3-rs
git clone https://github.com/magenta/magenta-realtime.git vendor/magenta-realtime
git -C vendor/magenta-realtime checkout 2adbefaa4d312f8f795deb201d239560e58370eb
git clone --depth 1 --filter=blob:none --sparse --branch v2.4.1 \
    https://github.com/google-ai-edge/LiteRT.git vendor/LiteRT
git -C vendor/LiteRT sparse-checkout set litert/c litert/cc litert/build_common
uv venv --python 3.12 .venv-jax-legacy
source export/env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps \
    -r export/requirements-linux.lock -e vendor/magenta-realtime
cargo build --locked --release --workspace --bins --examples
mrt models init --a2a --download-path "$PWD/models"
mrt checkpoints download mrt3_base --a2a --download-path "$PWD/models"
python export/reference.py
python export/build.py --dest engines/hybrid --transpose --half-encoder
bash export/package.sh
```

Notes:

* `source export/env.sh` must be run from the project root in every development
  shell. It selects the A4000 **by UUID** (override with `MRT3_GPU`), sets
  `PJRT_PLUGIN`, `LITERT_LIB`, `JAX_PLATFORMS=cuda`, the JAX compilation cache,
  the vendored ALSA `pkg-config` path and `LD_LIBRARY_PATH` for LiteRT and the
  NVIDIA wheels.
* The tested host uses JAX 0.11.1, below `sequence-layers`' declared minimum,
  hence `--no-deps`. This is a workstation recipe, not a portable engine
  format; re-export on the target GPU.
* `python export/build.py` refuses an existing directory and writes
  `settings.json` before compiling. `--frames` is capped at 250 because the
  fixture is 10 s.
* `export/package.sh` builds the CLI, copies the launcher, binary, runtime
  libraries, hybrid engine, MusicCoCa assets, upstream licence/model card and
  `docs/RUNTIME.md`, then smoke-tests `./mrt3 --help` with an empty environment.

## 6. Command reference

Run the packaged build (the launcher sets its own `MRT3_HOME`, `PJRT_PLUGIN`
and library paths and picks the A4000 by name):

```bash
app=./dist/mrt3-linux-sm86/mrt3
"$app" --list-devices
"$app" --input tests/fixtures/input_10s.wav --output my-bass.wav --benchmark
"$app" --live --input-device pipewire --output-device pipewire \
      --role bass --prompt 'warm upright bass' --dry-wet 0.7
"$app" --loopback tests/fixtures/input_10s.wav --seconds 30 --benchmark --rotate 60
```

Development runs use `target/release/mrt3` after `source export/env.sh`; when
started outside the project root, set `MRT3_HOME` to the project root so
`models/resources/musiccoca` and the default `engines/hybrid` resolve.

Options that change behaviour:

| Flag | Effect |
|---|---|
| `--engine DIR` | Engine directory; default `$MRT3_HOME/engines/hybrid` |
| `--input WAV` | Offline render; requires `--output` or `--benchmark` |
| `--output WAV` | New file only; 16-bit stereo 48 kHz |
| `--live` | Open input/output devices; never implied |
| `--loopback WAV` | Paced WAV through the live queues, no hardware |
| `--check-mic` | 6 s capture without loading the model; prints `frames quiet peak sustained` |
| `--replay-mic` | With `--check-mic`; plays the capture back through the output |
| `--record WAV` | Save generated-only audio during live/paced runs |
| `--mono` | Request one capture channel (duplicated internally) |
| `--dry-wet 0..1` | 0 = delayed input only, 1 = generated only (default 1) |
| `--offset-ms -200..400` | Initial playback shift; `+`/`-` change it by 5 ms live |
| `--seconds N` | Limit live/paced run |
| `--rotate N` | Alternate two prompts every N seconds (stress test) |
| `--benchmark` | Print GPU allocator stats and the summary line |
| `--trace CSV` | Per-frame timings and codes; treat as audio-bearing data |

Interactive stdin (live and paced): `+`, `-`, `role NAME`, `prompt TEXT`, `q`.
`role` and `prompt` are echoed as `role=…` and `style updated`; `+`/`-` echo
`offset_ms=…`. A 4-second gap in captured frames aborts with
`Audio input stalled`; a device error callback aborts with `Audio device error`.

Summary lines printed at exit — the first after offline/paced/live runs, the
second only for streamed runs:

```
frames=N peak=… encoder_mean_ms=… sampler_decoder_mean_ms=… total_mean_ms=…
p50_ms=… p95_ms=… p99_ms=… max_ms=… RTF=… over40=…
played_pairs=… dropped_frames=… underruns=… device_errors=… prompt_updates=… offset_ms=…
```

`RTF` is `total_mean_ms / 40`. `over40` counts frames at or above one frame
period. The histogram has 10 µs bins up to 1 s, so memory stays bounded on
indefinite live runs. Trace CSV columns:
`frame,enc_ms,sampler_decoder_ms,total_ms,in0..in7,out0..out11` (input codes
0–1023; unused output levels are `-1`).

## 7. Web control surface

Two servers share one session implementation.

### 7.1 `web/server.py` — generic, loopback by default

```bash
python3 web/server.py --host 127.0.0.1 --port 8080
```

Stdlib only, no shell, arguments passed as a list. The CLI child is started
only on demand, with `start_new_session=True`; `q` is written first, then
SIGTERM after `--stop-timeout` (8 s), then SIGKILL to the process group.

| Method | Path | Behaviour |
|---|---|---|
| GET | `/api/health` | `{"ok": true}` |
| GET | `/api/status` | state, logs, log entries, settings, pid |
| GET | `/api/devices` | input/output names from `--list-devices`; `?refresh=1` bypasses the 15 s cache |
| POST | `/api/start` | validate payload, spawn CLI, state `starting` |
| POST | `/api/command` | `role`, `prompt`, `offset`, `adjust`, `+`, `-`, `q` |
| POST | `/api/stop` | graceful stop; empty body accepted |
| GET | any other path | static file under `--web-root` |

`/api/start` accepts `prompt` (≤200 chars, no control characters), `role`,
`input_device`/`output_device` (≤128 chars), `mono` (strict bool), `dry_wet`
(finite 0–1), `offset_ms` (integer, −200…400). Unknown fields are rejected.
Commands are validated the same way; `offset` accepts an integer, `+` or `-`,
and snaps to the 5 ms grid by emitting repeated `+`/`-` lines.

Lifecycle: `starting` until a stderr line matches `^running` → `running`; exit
code 0 or an explicit stop → `stopped`; any other exit → `error`. `role=` and
`offset_ms=` lines update the server's copy of settings, so the UI reflects
changes made from the CLI too. `input_db=` lines are suppressed from the log
(the home UI uses them as a meter instead). Logs are a 400-entry deque.

The shipped UI is written against `home.py`: `app.js` always sends `gate_db`
and `record` on Start and polls `/api/takes` and `/api/mic-test`. The generic
`server.py` rejects `gate_db` and `record` as unknown fields, so Start fails
with `400 unknown field(s): gate_db` if you point the full UI at
`server.py`. Use `home.py` for the current UI, or strip those two fields.

Request guards: `Host` must match the bound address, `localhost` or
`127.0.0.1`; `Sec-Fetch-Site: cross-site`, `Origin: null`, a mismatched
`Origin`, a missing `Content-Type: application/json`, a missing/oversized
`Content-Length` are rejected (403/415/411/413). Responses carry
`X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy` and a
restrictive CSP; `Cache-Control: no-store`.

### 7.2 `web/home.py` — desktop + home LAN

```bash
python3 -B web/home.py --lan 192.168.1.189/24 --port 8766
```

Run it from the project root, and substitute the computer’s own private IPv4 address and subnet prefix. It binds
the same port on `127.0.0.1` and on the LAN interface; `--lan` must be a
private IPv4 interface (10/8, 172.16/12, 192.168/16). Each listener accepts
only clients inside its own network (`verify_request`), and `Host` must be
exactly `<address>:<port>`.

Additions over the base server:

* **`POST /api/mic-test`** — runs the CLI with `--check-mic` (+ `--replay-mic`
  when `{"replay": true}`), 18 s timeout, and returns
  `{frames, noise, peak, sustained}` in dBFS. `noise` is the median of
  the first 40 frames, `peak` the maximum, `sustained` the best median of five
  consecutive frames. The UI suggests a gate as
  `round(max(-60, min(-30, sustained-3, max(-46, noise+9))))`.
* **`GET /api/takes`** — names of `recordings/band-*.wav` matching
  `band-YYYYMMDD-HHMMSS-(demo|NNNNNN).wav`, newest first; symlinks and `.part`
  files are excluded.
* **`GET /takes/<name>`** — streams a take with `Accept-Ranges` and single-range
  support (206 + `Content-Range`), 64 KiB blocks.
* **Recording** — a `record` boolean in `/api/start` adds
  `--record recordings/band-<timestamp>-<microseconds>.wav`. The flag is reset
  after the start call; it must be set before Start.
* **Gate** — `gate_db` (strict integer, −60…−20) is exported as
  `MRT3_GATE_DB` for the child and reported in `/api/status`; `input_db` and
  `gate_open` are parsed from the CLI meter lines. Base `dry_wet` is 0.5 here.
* **Static allowlist** — only `/`, `/index.html`, `/style.css`, `/app.js` are
  served. A probe runs while the band is stopped; starting and probing are
  mutually exclusive (`409`).

UI behaviour (`web/app.js`, no dependencies): device lists come from the
server, roles and prompt ideas are static tables, the mix slider maps to
`--dry-wet`, the timing stepper emits `offset` commands, status polls
adaptively, saved takes refresh every 3 s, and logs are copyable with a
follow toggle. Device probing is slow on first load (it spawns the CLI), so a
refresh button and a 15 s server cache exist.

The home LAN UI has no pairing flow; open the configured LAN address directly. Restrict access to a trusted network.

## 8. Measured results

### 8.1 Timing (from `BENCHMARKS.md`)

Host: RTX A4000 16 GB (compute 8.6), CUDA 12.9, cuDNN 9.29, JAX/PJRT 0.11.1,
batch 1, 48 kHz stereo, 1,920 pairs/frame, 8 input and 12 output RVQ levels.

| Test | Frames | Mean ms | p50 | p95 | p99 | RTF |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid, ten-minute paced WAV | 14,999 | 37.040 | 37.464 | 38.110 | 39.340 | 0.9260 |
| Hybrid, virtual PipeWire devices | 348 | 36.431 | 36.930 | 37.680 | 41.690 | 0.9108 |
| Hybrid, packaged WAV render | 250 | 37.177 | 37.180 | 37.580 | 38.410 | 0.9294 |
| Reference, WAV render | 250 | 71.293 | 71.331 | 71.770 | 72.208 | 1.7823 |

These are frame-computation times after warmup, not microphone-to-ear latency.
The paced run changed prompts nine times with zero queue drops or underruns;
118 frames exceeded 40 ms and the maximum was 53.985 ms, absorbed by buffering.
GPU memory stayed at 12,204 MiB in samples after 30 s; process RSS rose from
1,824.51 to 2,138.03 MiB, peaking at 2,547.75 MiB — flat host memory is **not**
established. The “virtual PipeWire devices” row used a private PipeWire graph
with `pw-loopback`, not a physical microphone or speakers; it recorded nonzero
stereo audio with no reported drops, underruns or device errors across role,
prompt and offset changes.

### 8.2 Parity (fixed seed, 250 frames = 10 s)

| Check | Input tokens | Output tokens | PCM |
|---|---|---|---|
| Reference (full, standard sort) | 2,000 / 2,000 | 3,000 / 3,000 | bit-exact, peak error 0 |
| Hybrid | 2,000 / 2,000 | 167 / 3,000 | not exact |

The packaged hybrid render and the development hybrid render produced the same
WAV SHA-256: `7fb6e27ee6bddffea98feed185dadda3bbbced92e0da7b737823cadef976087c`.
MusicCoCa embeddings match the JAX reference with cosine ≈ 1.0 and identical
masked style tokens.

### 8.3 Re-verification on 2026-12-13

Performed while writing this document, on the same A4000, after
`source export/env.sh`:

* `cargo test --locked --release --workspace --offline` — 15 tests pass, 1
  ignored (the 9 GB reference integration test). Without `export/env.sh` the
  build fails in `alsa-sys` and `mrt3-engine`; see §10.
* `python3 -m unittest discover -s web -p 'test_*.py'` — 22 tests pass in
  1.7 s using the fake CLI.
* Packaged render, `dist/mrt3-linux-sm86/mrt3 --input tests/fixtures/input_10s.wav
  --output … --benchmark`: 250 frames, encoder 5.660 ms, sampler/decoder
  31.453 ms, mean 37.137 ms, p50 37.140, p95 38.140, p99 41.690, max 45.793,
  RTF 0.9284, 4 frames over 40 ms, peak amplitude 0.67017. WAV SHA-256 matched
  the value above. Allocator reported 11.70 GiB BFC pool
  (12,564,037,632 bytes), 4.78 GiB in use, 4.89 GiB peak.
* Hybrid trace + `python export/verify_parity.py --approximate`: input
  2,000/2,000, output 167/3,000, style cosine 1.0, masked style tokens equal,
  PCM cosine −0.0639, peak sample error 22,084, p50/p95/p99 37.089/37.880/39.828
  ms. The low PCM cosine with an exact input-token match is expected: one
  different sampled token early in the 12-level sequence changes the waveform.
* Reference trace + `verify_parity.py` (asserting mode): input 2,000/2,000,
  output 3,000/3,000, PCM cosine 1.0, peak error 0, bit-exact, p50/p95/p99
  71.093/71.763/72.433 ms.

No physical-interface latency or thermal measurement was repeated here; the paced soak is reported in `BENCHMARKS.md`.

## 9. Tests and stress tools

```bash
source export/env.sh
cargo test --locked --release --workspace            # unit tests
cargo clippy --workspace --all-targets -- -D warnings
python3 -m unittest discover -s web -p 'test_*.py' -v
cargo test --release -p mrt3-cli --test reference -- --ignored   # 9 GB, opt-in
python export/soak.py --engine engines/hybrid --out runs/soak --seconds 600 --rotate 60
python export/pipewire_check.py --out runs/pw --model
```

Coverage worth knowing: `FrameAssembler` (chunk boundaries, mono duplication,
odd stereo rejection), queue prefill/mix/starvation and sample-accurate offset,
input gate (3-of-5 opening, hysteresis, NaN/∞ handling, threshold clamps,
pending cap), role table, and the full HTTP contract via a fake CLI. `soak.py`
asserts zero drops/underruns/errors, RTF < 1, enough frames and the expected
number of prompt rotations after 30 s of warmup; `pipewire_check.py` builds a
private PipeWire graph with `pw-loopback`, records the output, and (with
`--model`) asserts `role=drums`, `prompt_updates=1` and `offset_ms=5` appear
while captured audio is non-silent.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `failed to run custom build command for alsa-sys` / `mrt3-engine` | `export/env.sh` not sourced: it sets the vendored ALSA `pkg-config` and LiteRT paths. Run it from the project root. |
| `source export/env.sh first` at startup | `PJRT_PLUGIN` unset (or running a `target/release` binary in a shell without the env). |
| `Cannot create new file X` | Output/trace/record path already exists; use a new name. |
| `Expected 48 kHz mono or stereo` | Input WAV must be 48 kHz, 1–2 channels; no resampling. |
| `Invalid audio` / `Incomplete stereo frame` | Empty file, non-finite samples, or an odd number of stereo samples. |
| `No default audio device` / `No such device; use --list-devices` | PipeWire/ALSA not running or the name is wrong; `--list-devices` prints `in ` / `out ` names verbatim. |
| `… has no compatible 48 kHz format` | Device exposes neither 48 kHz F32 nor I16 (mono capture tries 1 channel, stereo capture/output try 2). |
| `Audio input stalled` | No captured frame for 4 s: suspended device, unplugged interface, or a silent PipeWire source with the graph suspended. |
| `Audio device error` | CPAL error callback fired; check the log from the device. |
| `prompt queue busy` | More than two prompt changes before the worker drains; type them slower. |
| Band never starts (`gate=waiting`) | Input below the gate. Lower `MRT3_GATE_DB` (e.g. `-50`) or move the UI slider left. The meter line `input_db=… gate=…` is the fastest diagnosis. |
| Band starts on noise | Raise the gate toward −20 dBFS; use headphones so the generated audio does not re-trigger the microphone. |
| `PJRT allocator stats unavailable` | Plugin lacks `PJRT_Device_MemoryStats`; harmless, only `--benchmark` output is missing. |
| `Select one GPU by UUID with CUDA_VISIBLE_DEVICES` | More than one addressable device. `export/env.sh` and the launcher select the A4000 by UUID; set `MRT3_GPU`. |
| First start takes ~30–60 s | Expected: several GB of weights load and `warmup(12)` runs before `Running`. |
| `gpu_used_bytes` far below 12 GiB but pool is 11.7 GiB | XLA reserves the pool up front; compare `gpu_pool_bytes`, not `gpu_used_bytes`. |
| Web `403 unrecognized Host header` | Open the exact bound address (or `localhost`/`127.0.0.1`); a proxy that rewrites `Host` is rejected by design. |
| Web `403 cross-site request rejected` / `null Origin` | The page was loaded from `file://` or another origin; serve it from the server, don't open the HTML directly. |
| Web `415` / `411` / `413` | POSTs need `Content-Type: application/json`, `Content-Length`, and ≤16 KiB. |
| Web `409 cannot start while …` | One CLI at a time; stop first. `409` from `/api/mic-test` means the band is running. |
| Web `400 role must be one of …` | Roles are the seven strings in §3. |
| Web `400 unknown field(s): gate_db` | The full UI was pointed at `web/server.py`; that server has no gate/record fields. Use `home.py` or remove `gate_db`/`record` from the Start payload. |
| `error: cannot bind 127.0.0.1:PORT` | Port in use. Choose another free port; `home.py` defaults to `8766`. |
| Web UI shows “model load failed” | The child exited non-zero; `/api/status` `log_entries` carries stderr. Run the same command in a terminal for full CUDA/PJRT logs. |
| Saved take missing | Recording starts only if selected before Start and writes only after the first generated frame; a 44-byte `.part` means it stopped too early. |
| Take plays but does not seek | Range requests are single-range only; multi-range or malformed `Range` returns 416. |
| `dist/.../mrt3` works, `target/release/mrt3` cannot find the engine | The launcher exports `MRT3_HOME`; set it to the project root for development runs. |

Logs can contain prompts and device details; treat them as potentially sensitive. The web server has no user login; anyone on the allowed LAN can control it and download takes. Do not expose it to the internet. Trace CSVs contain audio codes and should be treated as
audio-bearing; do not publish them casually.

## 11. Attribution

Unofficial port of Google DeepMind Magenta RealTime 3. Weights:
<https://huggingface.co/google/magenta-realtime-3>, CC BY 4.0. The local export
changes tensor layout and, in fast mode, precision and the sampling
implementation. The bundled OpenXLA PJRT C header retains its Apache 2.0 notice
(`docs/licenses/OpenXLA-Apache-2.0.txt`); NVIDIA libraries keep their own terms.
`dist/` is a private workstation bundle and is not published.
