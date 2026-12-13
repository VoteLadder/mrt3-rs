"""Fixed-seed upstream JAX A2A reference. No extra offset imposed on model."""
import argparse,json,time
import numpy as np
import soundfile as sf
from codec import ROOT,encoder,chunks,jax
from magenta_rt.jax.system import MagentaRTSystem
from magenta_rt.config import MUSICCOCA,INPUT_SPECTROSTREAM,ROLE,ROLE_NAMES
from style import prompt

CFG={'musiccoca':1.4,'audio':0.6,'role':3.6}
def block(m,style,codes,role):
    x,c=m._build_conditioning({MUSICCOCA.key:style,INPUT_SPECTROSTREAM.key:codes,ROLE.key:[ROLE_NAMES.index(role)]})
    return x,c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=str,default=ROOT/'tests/fixtures/input_10s.wav');ap.add_argument('--output',type=str,default='tests/fixtures/golden');ap.add_argument('--prompt',default='warm upright bass');ap.add_argument('--role',choices=ROLE_NAMES,default='bass');a=ap.parse_args()
    path=ROOT/a.output
    if (path/'output_audio.wav').exists(): raise FileExistsError(path)
    path.mkdir(exist_ok=True,parents=True)
    p,es,fn=encoder(); encode=jax.jit(fn)
    frames=chunks(a.input); ts=[]; inc=[]
    for x in frames:
        start=time.perf_counter(); codes,es=encode(p,es,x); inc.append(np.asarray(codes)); ts.append((time.perf_counter()-start)*1000)
    inc=np.stack(inc[1:]); print('encoded',inc.shape,inc[:2],flush=True)
    np.save(path/'input_tokens.npy',inc)
    m=MagentaRTSystem(size='mrt3_base',cfg_scales=CFG,temperature=1.0,top_k=30)
    emb,style=prompt(m._style_model,a.prompt); print('style',emb.shape,style,flush=True)
    np.save(path/'style_embedding.npy',emb);np.save(path/'style_tokens.npy',style)
    state=m._jit_init_state(m._params,{})
    print('initial token state',jax.tree.map(lambda x:x.shape,state[0][1]),flush=True)
    wav=[]; out=[]; timings=[]
    for i,codes in enumerate(inc):
        t=time.perf_counter(); b,c=block(m,style,codes,a.role)
        if not i: print('condition',b.values,flush=True)
        y,state,_=m._jit_streaming_step(m._params,b,c,state)
        pcm=np.asarray(y.values).reshape(1920,2);wav.append(pcm);timings.append((time.perf_counter()-t)*1000)
        out.append((np.asarray(state[0][1].values).reshape(12)-6)%1024)
    pcm=np.concatenate(wav);out=np.stack(out)
    if not np.any(pcm) or not np.any(np.diff(inc,axis=0)) or not np.any(np.diff(out,axis=0)): raise ValueError('silent or constant sequence')
    np.save(path/'output_tokens.npy',out); sf.write(path/'output_audio.wav',pcm,48000,subtype='PCM_16')
    stats=dict(frames=len(inc),prompt=a.prompt,role=a.role,seed=0,style_levels=6,cfg=CFG,top_k=30,temperature=1.0,peak=int(abs(pcm.astype('int32')).max()),encoder_ms=np.percentile(ts[6:],[50,95,99]).tolist(),sampler_ms=np.percentile(timings[5:],[50,95,99]).tolist(),jax=jax.__version__)
    (path/'meta.json').write_text(json.dumps(stats,indent=2)+'\n'); print(stats,flush=True)
if __name__=='__main__':main()
