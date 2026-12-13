# RTX A4000 results

Linux, RTX A4000 (16 GB, compute capability 8.6), CUDA 12.9 runtime, cuDNN 9.29, JAX/PJRT 0.11.1. Batch 1, 48 kHz stereo, 1,920 sample pairs per frame, eight input and twelve output RVQ levels. The hybrid engine uses FP16 encoder convolutions, large BF16 transformer matrices, reordered kernels, and the normal decoder convolution precision. The sampler and decoder share one executable.

| Test | Frames | Mean ms | p50 ms | p95 ms | p99 ms | RTF |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid, ten-minute paced WAV | 14,999 | 37.040 | 37.464 | 38.110 | 39.340 | 0.9260 |
| Hybrid, virtual PipeWire devices | 348 | 36.431 | 36.930 | 37.680 | 41.690 | 0.9108 |
| Hybrid, packaged WAV render | 250 | 37.177 | 37.180 | 37.580 | 38.410 | 0.9294 |
| Reference, WAV render | 250 | 71.293 | 71.331 | 71.770 | 72.208 | 1.7823 |

Timings measure frame computation after warmup, not microphone-to-ear latency. The paced run changed prompts nine times and had zero queue drops or underruns. 118 frames exceeded 40 ms; the maximum was 53.985 ms. Buffering absorbed these overruns. GPU memory stayed at 12,204 MiB in samples after 30 seconds. Process RSS increased from 1,824.51 to 2,138.03 MiB, peaking at 2,547.75 MiB; the test does not establish flat host memory.

The separate PipeWire run used the Rust CLI with a private audio graph, not a physical microphone or speakers. It recorded nonzero stereo audio with no reported drops, underruns or device errors during role, prompt and offset changes.

For the ten-second fixture, the full-weight native reference matched all 2,000 input tokens, all 3,000 output tokens and every PCM sample from the fixed-seed JAX harness. The hybrid run matched all input tokens but only 167 of 3,000 sampled output tokens; it is not bit-equivalent. The packaged hybrid render and the development hybrid render had the same WAV SHA-256: `7fb6e27ee6bddffea98feed185dadda3bbbced92e0da7b737823cadef976087c`.
