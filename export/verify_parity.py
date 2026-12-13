"""Compare real native frame traces and audio to the fixed-seed JAX run.
No teacher forcing. --approximate reports drift rather than asserting equality.
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np
import soundfile as sf


def cosine(x,y):
    x=x.astype(np.float64).ravel();y=y.astype(np.float64).ravel()
    return float(np.clip(x@y/(np.linalg.norm(x)*np.linalg.norm(y)), -1, 1))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('wav',type=Path);ap.add_argument('trace',type=Path)
    ap.add_argument('--golden',type=Path,default=Path('tests/fixtures/golden'));ap.add_argument('--approximate',action='store_true');a=ap.parse_args()
    g=a.golden;meta=json.loads((g/'meta.json').read_text());n=meta['frames']
    ref,hz=sf.read(g/'output_audio.wav',always_2d=True,dtype='int16');pcm,rate=sf.read(a.wav,always_2d=True,dtype='int16')
    if hz!=48000 or rate!=hz or pcm.shape!=ref.shape or pcm.shape!=(1920*n,2):raise ValueError('wrong rate, channels or duration')
    if not np.any(pcm):raise ValueError('silent render')
    trace=np.genfromtxt(a.trace,delimiter=',',names=True)
    if len(trace)!=n or not np.array_equal(trace['frame'],np.arange(n)):raise ValueError('missing or duplicate frames')
    result={};exact=True
    for name,width,key in [('input',8,'in'),('output',12,'out')]:
        target=np.load(g/(name+'_tokens.npy'));got=np.stack([trace[key+str(i)] for i in range(width)],axis=1)
        if target.shape!=got.shape or not np.all((got>=0)&(got<1024)&(got==np.floor(got))):raise ValueError(name+' invalid codes')
        mismatch=np.flatnonzero(np.any(target!=got,axis=1));exact=exact and not len(mismatch)
        result[name]={'matches':int((got==target).sum()),'total':int(got.size),'first_mismatch':int(mismatch[0]) if len(mismatch) else None}
    style=subprocess.check_output(['target/release/examples/style',meta['prompt']],text=True).splitlines()
    emb,tokens=map(lambda s:np.array(json.loads(s)),style)
    target=np.load(g/'style_embedding.npy').reshape(-1)
    if emb.shape!=(768,) or target.shape!=emb.shape or tokens.shape!=(12,): raise ValueError('invalid MusicCoCa layout')
    tokens[6:]=-1
    result['style_cosine']=cosine(emb,target);result['masked_style_equal']=bool(np.array_equal(tokens,np.load(g/'style_tokens.npy').reshape(12)))
    result['pcm_cosine']=cosine(pcm,ref);result['peak_pcm_error']=int(np.max(np.abs(pcm.astype(np.int32)-ref)))
    result['bit_exact_pcm']=bool(np.array_equal(pcm,ref));result['frames']=n
    result['p50_p95_p99_ms']=np.percentile(trace['total_ms'],[50,95,99]).round(3).tolist()
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['masked_style_equal'] or result['style_cosine']<=.999:raise SystemExit('style mismatch')
    if not a.approximate and not (exact and result['bit_exact_pcm']):raise SystemExit('native/JAX mismatch')

if __name__=='__main__': main()
