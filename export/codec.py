"""Streaming SpectroStream encoder and offline frame alignment for MRT3."""
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from flax.traverse_util import unflatten_dict
from sequence_layers import jax as sl
from magenta_rt import paths
from magenta_rt.jax import spectrostream

ROOT = Path(__file__).resolve().parents[1]
paths.set_magenta_home(ROOT / 'models')
CHECKPOINT = ROOT / 'models/checkpoints/mrt3_base.safetensors'

def weights(path, prefix='', compact=False):
    params = {}
    with safe_open(path, framework='numpy') as f:
        for key in f.keys():
            if not key.startswith(prefix):
                continue
            x = f.get_tensor(key)
            if compact and '/depthformer/' in key and x.ndim >= 2 and x.size >= 65536:
                x = x.astype(jnp.bfloat16)
            params[tuple(key.split('/'))] = jax.device_put(x)
    return unflatten_dict(params)

# The published Lambda supports stereo, but its validator declares mono only.
# Adapt only the input spec. Keep all STFT and learned ops unchanged.
import dataclasses
_stft = spectrostream.spectrostream_stft_config
def stereo_stft(*args, **kwargs):
    cfg = _stft(*args, **kwargs)
    layers = list(cfg.layers)
    layers[1] = dataclasses.replace(layers[1],expected_input_spec=sl.ShapeDType((481,2),jnp.complex64))
    return dataclasses.replace(cfg,layers=layers)
spectrostream.spectrostream_stft_config = stereo_stft

def encoder():
    enc = weights(paths.spectrostream_dir()/'encoder.safetensors')
    enc['params']['quantizer'] = weights(CHECKPOINT,'params/soundstream/quantizer/')['params']['soundstream']['quantizer']
    net = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=12, encoded_truncation_level=8, use_unique_codes=False).make()
    def init(m):
        return m.waveform_to_codes_layer.get_initial_state(1, jax.ShapeDtypeStruct((2,),jnp.float32),training=False,constants={})
    def advance(m,x,s):
        return m.waveform_to_codes_layer.step(sl.Sequence.from_values(x.reshape(1,1920,2)),s,training=False,constants={})
    def step(p,s,x):
        y,s = net.apply(p,x,s,method=advance)
        return y.values.reshape(8),s
    state = net.apply(enc,method=init)
    return enc,state,step

def chunks(path):
    import soundfile as sf
    x,rate=sf.read(path,dtype='float32',always_2d=True)
    if rate != 48000 or x.shape[1] not in (1,2) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Use finite mono/stereo 48 kHz input')
    if x.shape[1]==1: x=np.repeat(x,2,axis=1)
    return np.pad(x,((0,(-len(x))%1920+1920),(0,0))).reshape(-1,1920,2)

if __name__=='__main__':
    from magenta_rt.config import SILENT_SPECTROSTREAM_TOKENS
    from time import perf_counter
    p,s,step=encoder()
    fn=jax.jit(step)
    test=chunks(ROOT/'tests/fixtures/input_10s.wav')
    print('encoder params/state:',len(jax.tree.leaves(p)),len(jax.tree.leaves(s)),flush=True)
    for x in [np.zeros_like(test[0])]*5+list(test[:6]):
        t=perf_counter(); codes,s=fn(p,s,x); print(np.asarray(codes),round(1000*(perf_counter()-t),2),'ms',flush=True)
    print('published silent tokens',SILENT_SPECTROSTREAM_TOKENS[:8])
