# Source from project root. Select by UUID, not CUDA index.
export MAGENTA_HOME="$PWD" MRT3_HOME="$PWD"
export CUDA_VISIBLE_DEVICES="${MRT3_GPU:-$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '$1=="NVIDIA RTX A4000" {print $2; exit}')}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/local/jax-cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export VIRTUAL_ENV="$PWD/.venv-jax-legacy"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PKG_CONFIG_PATH="$PWD/local/alsa/usr/lib/x86_64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LIBRARY_PATH="$PWD/local/alsa/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LITERT_LIB="$VIRTUAL_ENV/lib/python3.12/site-packages/ai_edge_litert"
export LD_LIBRARY_PATH="$LITERT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PJRT_PLUGIN="$VIRTUAL_ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so"
for dir in "$VIRTUAL_ENV"/lib/python3.12/site-packages/nvidia/*/lib; do export LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; done
