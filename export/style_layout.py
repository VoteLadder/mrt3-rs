"""Inspect the actual bundled LiteRT models and freeze the mapper seed."""
import numpy as np
from magenta_rt.musiccoca import MusicCoCa
from magenta_rt import paths
from pathlib import Path
paths.set_magenta_home(Path(__file__).resolve().parents[1]/'models')
model = MusicCoCa()
for net in [model._text_encoder,model._mapper,model._quantizer]:
    for group in (net.get_input_details(),net.get_output_details()):
        print([(p['name'],p['shape'].tolist(),p['dtype'].__name__) for p in group])
width = model._mapper.get_input_details()[1]['shape'].prod()
noise=np.random.RandomState(0).randn(width).astype('<f4')
out = Path(__file__).resolve().parents[1]/'crates/mrt3-pipeline/src/mapper-noise.f32'
if out.exists(): assert out.read_bytes()==noise.tobytes()
else: out.write_bytes(noise.tobytes())
