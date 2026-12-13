"""Check token range, diversity, silence and bass-band energy. Not a listening test."""
from pathlib import Path
import numpy as np
import soundfile as sf
import sys

def audio(w):
    samples,sr=sf.read(w,always_2d=True)
    assert sr==48000 and samples.shape[1]==2 and np.isfinite(samples).all()
    rms=np.sqrt(np.mean(samples[:len(samples)//1920*1920].reshape(-1,3840)**2,axis=1))
    energy=abs(np.fft.rfft(samples.mean(-1)*np.hanning(len(samples))))**2
    hz=np.fft.rfftfreq(len(samples),1/sr)
    print('PCM',len(samples),'peak',np.abs(samples).max().round(4),'rms quantiles',np.round(np.percentile(rms,[5,50,95]),4),'silent frames',sum(rms<1e-4),'bass energy(30-250 Hz)',round(float(energy[(hz>30)&(hz<250)].sum()/max(1e-18,energy.sum())),3),'peak Hz',round(float(hz[energy.argmax()]),2))
    return samples
for name in sys.argv[1:]:
    p=Path(name);print(p)
    if p.is_file(): audio(p);continue
    t=np.load(p/'output_tokens.npy');print('tokens',t[:2].tolist(),'unique per level',[len(np.unique(col)) for col in t.T])
    print('top codes per level',[int(np.bincount(col).max()) for col in t.T if col.min()>=0]);audio(p/('test.wav' if (p/'test.wav').exists() else 'output_audio.wav'))
