# MRT3 — Linux / RTX A4000

Use headphones. Run `./mrt3 --list-devices` to see device names. No microphone
or speakers open unless you supply `--live`. The program does not download
models or invoke Python. Provide enough free GPU memory for the CUDA runtime
(about 12 GiB on the tested A4000), the NVIDIA driver and an ALSA/PipeWire host.

```sh
./mrt3 --input guitar.wav --output accompaniment.wav --prompt 'warm upright bass' --role bass --benchmark
./mrt3 --live --input-device pipewire --output-device pipewire --dry-wet 0.7
```

Use a 48 kHz mono or stereo source. `--mono` requests one capture channel.
`--dry-wet 1` outputs accompaniment only. `0` plays the delayed input; do not
mix it with another monitor of the same input. The live path buffers around
320 ms plus device latency. Start with `--offset-ms 0`; use `+` or `-` then
Enter to shift playback by 5 ms. Positive values delay playback. In the same
terminal enter `role drums`, `prompt tight jazz drums`, or `q` to exit.
Roles: bass, drums, other, bass+drums, bass+other, drums+other, bass+drums+other.

For a silent hardware-free run use `--loopback guitar.wav --seconds 30 --benchmark`.
Add `--trace path.csv` for timings and RVQ tokens (these contain audio information).
Use new filenames; output files are not overwritten. Startup loads several GB
and warms the model before audio starts. The fast engine uses mixed precision;
it does not reproduce the exact sampled output of the reference engine.

Private workstation package. Google DeepMind Magenta RealTime 3 weights, CC BY 4.0,
https://huggingface.co/google/magenta-realtime-3, converted for XLA/CUDA and
mixed precision. See `notices/MODEL-MRT3.md` and the upstream Apache-2.0 license.
NVIDIA and other third-party libraries remain subject to their own terms.
Do not redistribute this local bundle without reviewing those terms.
