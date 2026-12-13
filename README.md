# mrt3-rs

Generate a backing track from live audio or a WAV file with [Google DeepMind Magenta RealTime 3](https://github.com/magenta/magenta-realtime). The Linux application runs locally: Rust handles audio and scheduling, LiteRT runs MusicCoCa on the CPU, and XLA/PJRT runs SpectroStream and the transformer on CUDA. Python is used for export and validation, not for playback or prompt changes.

**Listen first:** [10-second input](tests/fixtures/input_10s.wav) · [generated bass only](examples/bass.wav). The input is a synthetic two-tone test, not a performance. Download the WAV files if GitHub does not show an audio player.

## Web controls

After building and packaging below, start the dashboard from the project root. Replace the example with this computer's private IPv4 address and subnet prefix, as shown by `ip -br -4 address`:

```bash
python3 web/home.py --lan 192.168.1.189/24 --port 8766
```

Open http://127.0.0.1:8766/ on the computer running MRT3. This control page selects the **computer's** PipeWire audio devices; it does not capture a remote browser's microphone or stream the output to that browser. Use headphones to prevent feedback. Start loads and warms the model; initial startup can take a minute. Choose an input and output, enable mono for a single-channel input, and choose a role and prompt. With the home wrapper described in [implementation and setup](docs/IMPLEMENTATION.md), you can test the microphone, adjust its start threshold, record the generated band, and listen to saved takes.

**LAN security:** the optional home wrapper has no login, and anyone on its allowed subnet can control the engine and access saved takes. Use only on a trusted network; do not expose it to the public internet. The IP address shown in examples is a private LAN address: substitute your own.

## Try an existing installation

From the project root, after packaging:

```bash
pw-play examples/bass.wav
app=./dist/mrt3-linux-sm86/mrt3
"$app" --list-devices
```

Use **headphones** and start at low volume to avoid feedback. Select your mic or interface as the PipeWire source, then run:

```bash
./dist/mrt3-linux-sm86/mrt3 --live --input-device pipewire --output-device pipewire --role bass --prompt 'warm upright bass' --dry-wet 0.7
```

Wait for `Running`, then play. Type a command and press Enter: `role drums`, `prompt tight jazz drums`, `+` or `-` for 5 ms playback adjustment, or `q` to quit. `--mono` duplicates a mono source. The model processes 40 ms frames, but live playback buffers about 320 ms plus interface latency. Use direct monitoring with `--dry-wet 1` to hear your own playing without that delay.

To render accompaniment only without opening any audio devices:

```bash
./dist/mrt3-linux-sm86/mrt3 --input tests/fixtures/input_10s.wav --output my-bass.wav --benchmark
pw-play my-bass.wav
```

Replace the input with your own 48 kHz mono or stereo WAV. Output files must be new. See [runtime controls](docs/RUNTIME.md) and [benchmark results](BENCHMARKS.md).

## Build from a fresh clone

**Experimental:** these are the steps used on the development workstation, not a verified clean-machine installation. Local dependencies, GPU memory, drivers and disk requirements may differ; report build failures with the relevant logs (remove personal details first).

The repository contains source and test audio, **not** model weights, CUDA libraries or compiled GPU programs. The target is Linux x86-64 with an RTX A4000 (16 GB), a CUDA 12 compatible NVIDIA driver, a current Rust toolchain (edition 2024), a C++17 compiler, `pkg-config`, ALSA development headers, `uv` and Git. For live audio, install PipeWire and its ALSA plugin. Use a disk with space for the checkpoint, virtual environment, exported engines and local package. Setup needs internet; use only trusted model files and compiled programs.

```bash
git clone https://github.com/VoteLadder/mrt3-rs.git
cd mrt3-rs
git clone https://github.com/magenta/magenta-realtime.git vendor/magenta-realtime
git -C vendor/magenta-realtime checkout 2adbefaa4d312f8f795deb201d239560e58370eb
git clone --depth 1 --filter=blob:none --sparse --branch v2.4.1 https://github.com/google-ai-edge/LiteRT.git vendor/LiteRT
git -C vendor/LiteRT sparse-checkout set litert/c litert/cc litert/build_common
uv venv --python 3.12 .venv-jax-legacy
source export/env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -r export/requirements-linux.lock -e vendor/magenta-realtime
cargo build --locked --release --workspace --bins --examples
mrt models init --a2a --download-path "$PWD/models"
mrt checkpoints download mrt3_base --a2a --download-path "$PWD/models"
python export/reference.py
python export/build.py --dest engines/hybrid --transpose --half-encoder
bash export/package.sh
```

Run `source export/env.sh` from the project root in each **development** shell. It selects the A4000 by UUID; set `MRT3_GPU` to a specific UUID first if necessary. The tested AVX-only host uses JAX 0.11.1, below `sequence-layers`' declared JAX minimum. This is why the pinned environment is installed with `--no-deps`. This is a workstation recipe, not a portable CUDA engine format. Re-export on the target GPU. The package launcher sets its own library paths.

## Validate

```bash
source export/env.sh
cargo test --locked --release --workspace
cargo clippy --workspace --all-targets -- -D warnings
python export/build.py --dest engines/reference --full --standard-sort
cargo test --release -p mrt3-cli --test reference -- --ignored
mkdir -p runs
target/release/mrt3 --engine engines/reference --input tests/fixtures/input_10s.wav --output runs/ref.wav --trace runs/ref.csv
python export/verify_parity.py runs/ref.wav runs/ref.csv
python export/soak.py --engine engines/hybrid --out runs/soak --seconds 600 --rotate 60
```

The reference path prioritizes agreement with JAX, not speed. Use `--approximate` with the parity script to report drift for the fast model. Trace files contain audio tokens; keep them private. Choose fresh output paths for reruns.

## Attribution

Unofficial port. Google DeepMind's [MRT3 weights](https://huggingface.co/google/magenta-realtime-3) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Local export changes layout and, in fast mode, precision and token sampling implementation. See the upstream [model card](https://github.com/magenta/magenta-realtime/blob/2adbefaa4d312f8f795deb201d239560e58370eb/MODEL-MRT3.md). The included OpenXLA PJRT C header retains its Apache 2.0 notice. The local runtime bundle includes third-party software and weights and is not published here.
