#!/usr/bin/env bash
# Resolve assets relative to this package; leave input/output paths relative to caller.
set -euo pipefail
export MRT3_HOME="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PJRT_PLUGIN="$MRT3_HOME/lib/xla_cuda_plugin.so"
export LD_LIBRARY_PATH="$MRT3_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n ${MRT3_GPU:-} ]]; then
    export CUDA_VISIBLE_DEVICES="$MRT3_GPU"
else
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '$1=="NVIDIA RTX A4000" && !found {print $2;found=1}')
    export CUDA_VISIBLE_DEVICES
fi
exec "$MRT3_HOME/bin/mrt3" "$@"
