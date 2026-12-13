"""Offline MusicCoCa prompt compiler. No model calls on the callback thread."""
import sys
from pathlib import Path
import numpy as np
from magenta_rt import paths
from magenta_rt.musiccoca import MusicCoCa
paths.set_magenta_home(Path(__file__).resolve().parents[1]/'models')

def prompt(model,text):
    emb=model.embed(text,use_mapper=True,seed=0)
    codes=np.asarray(model.tokenize(emb),np.int32).reshape(-1)
    if codes.shape != (12,) or np.any((codes<0)|(codes>1023)):
        raise ValueError('Invalid MusicCoCa codebook output')
    codes=codes.copy(); codes[6:]=-1
    return np.asarray(emb),codes

if __name__=='__main__':
    model=MusicCoCa()
    for text in sys.argv[1:]:
        _,codes=prompt(model,text)
        print(' '.join(map(str,codes)),flush=True)
