"""Inspect the downloaded MRT3 checkpoint without loading model tensors."""
from pathlib import Path
from safetensors import safe_open

path = Path(__file__).resolve().parents[1] / 'models/checkpoints/mrt3_base.safetensors'
with safe_open(path, framework='numpy', device='cpu') as handle:
    keys = handle.keys()
    print('Checkpoint:', path)
    print('Bytes:', path.stat().st_size)
    print('Tensor count:', len(keys))
    for key in keys[:3]:
        print(key, handle.get_slice(key).get_shape())
